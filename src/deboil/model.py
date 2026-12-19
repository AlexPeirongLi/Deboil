"""The Deboil model: fit on a collection, then build a Mask for any section."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deboil.config import Config
from deboil.detect import Detection, detect
from deboil.errors import DeboilError, ModelVersionError, NotFittedError, TooFewSectionsError
from deboil.mask import HiddenCharacters, Mask, build_mask, hide_characters
from deboil.normalise import normalise
from deboil.protect import RuleSet, load_rulepacks

if TYPE_CHECKING:
    from deboil.report import ScanReport

SCHEMA_VERSION = 1
HARD_MINIMUM_SECTIONS = 5
NEW_DATA_WARNING_SHARE = 0.2
FLAGGED_SHARE_SAMPLE = 2000


def section_hash(section: str) -> str:
    """Short hash of a section, used only to tell fitted sections from new ones."""
    return hashlib.blake2b(section.encode("utf-8"), digest_size=4).hexdigest()


class DeboilWarning(UserWarning):
    """fit() worked, but the result may not be reliable."""


class Deboil:
    """Learns the boilerplate of a collection and masks sections with it.

    Example:
        >>> model = Deboil().fit(sections)
        >>> masks = model.transform(sections)
    """

    def __init__(self, config: Config | None = None, **overrides: Any) -> None:
        base = config if config is not None else Config()
        known = {item.name for item in dataclasses.fields(Config)}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise DeboilError(f"unknown settings {unknown}; known settings: {sorted(known)}")
        self.config = dataclasses.replace(base, **overrides)
        self.rules: RuleSet = load_rulepacks(self.config.protect)
        self._detection: Detection | None = None
        self._boilerplate: frozenset[str] = frozenset()
        self._fitted_hashes: frozenset[str] = frozenset()
        self._fitted_count = 0
        self._new_hashes: set[str] = set()
        self._warned_new_data = False

    @classmethod
    def for_templates(cls, config: Config | None = None, **overrides: Any) -> Deboil:
        """A model for collections whose documents share a template (NDAs, leases, forms).

        Turns off the template-peak check and the flagged-share cap, so the most
        common repeat is always treated as boilerplate. Use it to pick the right
        document among many that look alike: on 95 ContractNLI NDAs it put the right
        document first for 0.646 of questions against 0.320 for plain BM25. It does
        not help find the right passage inside a document, and on collections without
        a shared template it can make search worse.
        """
        settings: dict[str, Any] = {"min_prominence": None, "max_flagged_share": None}
        settings.update(overrides)
        return cls(config, **settings)

    @property
    def is_fitted(self) -> bool:
        return self._detection is not None

    @property
    def detection(self) -> Detection:
        if self._detection is None:
            raise NotFittedError("call fit() first")
        return self._detection

    @property
    def threshold(self) -> int:
        """Number of sections a run must appear in to count as boilerplate."""
        return self.detection.threshold

    @property
    def threshold_reason(self) -> str:
        return self.detection.reason

    @property
    def boilerplate(self) -> tuple[str, ...]:
        """The boilerplate runs, sorted."""
        return self.detection.boilerplate

    def fit(self, sections: Sequence[str], documents: Sequence[str] | None = None) -> Deboil:
        """Learn the boilerplate runs from the whole collection.

        ``documents`` optionally gives the document id of each section. Runs are
        then counted once per document rather than once per section.
        """
        if isinstance(sections, str):
            raise DeboilError("fit() takes a list of sections, not a single string")
        if documents is not None and len(documents) != len(sections):
            raise DeboilError(f"{len(documents)} document ids for {len(sections)} sections")
        if len(sections) < HARD_MINIMUM_SECTIONS:
            raise TooFewSectionsError(
                f"{len(sections)} sections; at least {HARD_MINIMUM_SECTIONS} are needed"
            )
        if len(sections) < self.config.min_sections:
            warnings.warn(
                f"only {len(sections)} sections; boilerplate detection is unreliable below "
                f"{self.config.min_sections}",
                DeboilWarning,
                stacklevel=2,
            )
        texts = [normalise(section).lowered for section in sections]
        self._set_fitted_sections(len(sections), {section_hash(section) for section in sections})
        detection = detect(
            texts,
            self.config.ngram_length,
            self.config.min_share,
            documents,
            self._flagged_share_function(sections),
            self.config.max_flagged_share,
            self.config.min_prominence,
        )
        if detection.reason.startswith("auto: no template found"):
            warnings.warn(
                "no repeated template found, so nothing is treated as boilerplate and "
                "search works like plain BM25; deboil helps collections built from "
                "copied templates (see threshold_reason)",
                DeboilWarning,
                stacklevel=2,
            )
        if detection.capped is not None:
            old_threshold, old_share, new_share = detection.capped
            warnings.warn(
                f"the automatic threshold {old_threshold} flagged {old_share:.0%} of tokens; "
                f"raised to {detection.threshold} ({new_share:.0%} flagged) to stay within "
                f"max_flagged_share={self.config.max_flagged_share}",
                DeboilWarning,
                stacklevel=2,
            )
        self._set_detection(detection)
        return self

    def transform(self, sections: Sequence[str]) -> list[Mask]:
        """Build one Mask per section. Works on sections that were not in fit()."""
        if isinstance(sections, str):
            raise DeboilError("transform() takes a list of sections, not a single string")
        self.detection  # noqa: B018  (raises NotFittedError before any work)
        self._track_new_sections(sections)
        return [
            build_mask(
                section,
                self._boilerplate,
                self.config.ngram_length,
                self.config.cover_threshold,
                self.rules,
                self._allow_phrases(),
                self.config.chinese_tokens,
            )
            for section in sections
        ]

    def fit_transform(
        self, sections: Sequence[str], documents: Sequence[str] | None = None
    ) -> list[Mask]:
        return self.fit(sections, documents).transform(sections)

    def scan(self, sections: Sequence[str], ids: Sequence[str] | None = None) -> ScanReport:
        """Build the scan report for a collection (usually the one given to fit())."""
        from deboil.report import build_scan_report

        return build_scan_report(self, sections, ids)

    def hidden_characters(self, section: str) -> HiddenCharacters:
        """Character-level hidden flags for one section (used by phrase families)."""
        self.detection  # noqa: B018
        return hide_characters(
            section,
            self._boilerplate,
            self.config.ngram_length,
            self.rules,
            self._allow_phrases(),
        )

    def to_dict(self) -> dict[str, Any]:
        """The model as plain data, in the shape of the model file."""
        detection = self.detection
        return {
            "schema_version": SCHEMA_VERSION,
            "config": dataclasses.asdict(self.config),
            "threshold": detection.threshold,
            "threshold_reason": detection.reason,
            "boilerplate": list(detection.boilerplate),
            "fitted_sections": self._fitted_count,
            "section_hashes": sorted(self._fitted_hashes),
        }

    def to_json(self) -> str:
        """Deterministic JSON: the same model always gives the same bytes."""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=1)

    def fingerprint(self) -> str:
        """SHA-256 of the model file content; an index can check it matches its model."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> None:
        """Write the model file (JSON with ``schema_version``)."""
        try:
            Path(path).write_text(self.to_json() + "\n", encoding="utf-8")
        except OSError as error:
            raise DeboilError(f"cannot write model file {str(path)!r}: {error}") from error

    @classmethod
    def load(cls, path: str | Path) -> Deboil:
        """Read a model file written by save()."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise DeboilError(f"cannot read model file {str(path)!r}: {error}") from error
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Deboil:
        if not isinstance(data, dict) or "schema_version" not in data:
            raise DeboilError("not a deboil model: 'schema_version' is missing")
        if data["schema_version"] != SCHEMA_VERSION:
            raise ModelVersionError(
                f"model schema {data['schema_version']}; this release reads {SCHEMA_VERSION}"
            )
        try:
            model = cls(Config(**data["config"]))
            detection = Detection(
                int(data["threshold"]), str(data["threshold_reason"]), tuple(data["boilerplate"])
            )
        except (KeyError, TypeError) as error:
            raise DeboilError(f"model file is incomplete or malformed: {error}") from error
        model._set_detection(detection)
        hashes = data.get("section_hashes", [])
        if not isinstance(hashes, list):
            raise DeboilError("model file is malformed: 'section_hashes' must be a list")
        model._set_fitted_sections(int(data.get("fitted_sections", 0)), set(map(str, hashes)))
        return model

    def _set_detection(self, detection: Detection) -> None:
        self._detection = detection
        self._boilerplate = frozenset(detection.boilerplate)

    def _flagged_share_function(self, sections: Sequence[str]) -> Callable[[frozenset[str]], float]:
        """Share of tokens a set of runs flags, measured on a fixed sample of sections."""
        count = min(FLAGGED_SHARE_SAMPLE, len(sections))
        sample = [
            sections[index]
            for index in sorted(random.Random(0).sample(range(len(sections)), count))
        ]
        allow = self._allow_phrases()

        def flagged_share(boilerplate: frozenset[str]) -> float:
            flagged = tokens = 0
            for section in sample:
                mask = build_mask(
                    section,
                    boilerplate,
                    self.config.ngram_length,
                    self.config.cover_threshold,
                    self.rules,
                    allow,
                    self.config.chinese_tokens,
                )
                flagged += sum(mask.flags)
                tokens += len(mask.flags)
            return flagged / tokens if tokens else 0.0

        return flagged_share

    def _set_fitted_sections(self, count: int, hashes: set[str]) -> None:
        self._fitted_count = count
        self._fitted_hashes = frozenset(hashes)
        self._new_hashes = set()
        self._warned_new_data = False

    def _track_new_sections(self, sections: Sequence[str]) -> None:
        """Warn once when sections unseen by fit() pass 20% of the fitted collection."""
        if self._warned_new_data or not self._fitted_count:
            return
        for section in sections:
            digest = section_hash(section)
            if digest not in self._fitted_hashes:
                self._new_hashes.add(digest)
        limit = NEW_DATA_WARNING_SHARE * self._fitted_count
        if len(self._new_hashes) > limit:
            self._warned_new_data = True
            warnings.warn(
                f"{len(self._new_hashes)} new sections since fit() on {self._fitted_count}; "
                f"refit when more than "
                f"{NEW_DATA_WARNING_SHARE:.0%} of the collection is new",
                DeboilWarning,
                stacklevel=3,
            )

    def _allow_phrases(self) -> tuple[str, ...]:
        return tuple(self.config.allow) + self.rules.allow
