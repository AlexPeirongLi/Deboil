"""Settings for a Deboil model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from deboil.errors import DeboilError
from deboil.tokenize import ChineseTokens

MinShare = float | Literal["auto"]


@dataclass
class Config:
    """All settings of a Deboil model. Defaults follow docs/DESIGN.md.

    Attributes:
        ngram_length: length of the character runs the detector counts.
        min_share: "auto" (most common count in the document-frequency histogram)
            or a share of sections between 0 and 1.
        min_sections: below this many sections, fit() warns.
        cover_threshold: a word is boilerplate only if at least this share of its
            characters is covered by boilerplate runs.
        protect: rule packs to load: built-in names or paths to .yaml files.
        allow: phrases that are never hidden.
        chinese_tokens: "bigrams" (overlapping character pairs) or "words"
            (rjieba segmentation, needs the ``cjk`` extra).
        min_prominence: with min_share "auto", the most common count must be a
            template peak at least this many times its neighbouring histogram
            bins, or nothing is boilerplate; None turns the check off.
        max_flagged_share: with min_share "auto", raise the threshold until at
            most this share of tokens is boilerplate; None (the default) turns
            the cap off.
    """

    ngram_length: int = 6
    min_share: MinShare = "auto"
    min_sections: int = 20
    cover_threshold: float = 0.8
    protect: list[str] = field(default_factory=lambda: ["generic"])
    allow: list[str] = field(default_factory=list)
    chinese_tokens: ChineseTokens = "bigrams"
    min_prominence: float | None = 2.0
    max_flagged_share: float | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise DeboilError if any setting is out of range."""
        if not isinstance(self.ngram_length, int) or self.ngram_length < 2:
            raise DeboilError(f"ngram_length must be an integer >= 2, got {self.ngram_length!r}")
        if self.min_share != "auto" and not (
            isinstance(self.min_share, int | float) and 0 < self.min_share <= 1
        ):
            raise DeboilError(f'min_share must be "auto" or in (0, 1], got {self.min_share!r}')
        if not isinstance(self.min_sections, int) or self.min_sections < 1:
            raise DeboilError(f"min_sections must be a positive integer, got {self.min_sections!r}")
        if not 0 < self.cover_threshold <= 1:
            raise DeboilError(f"cover_threshold must be in (0, 1], got {self.cover_threshold!r}")
        if self.chinese_tokens not in ("bigrams", "words"):
            raise DeboilError(
                f'chinese_tokens must be "bigrams" or "words", got {self.chinese_tokens!r}'
            )
        if self.min_prominence is not None and not (
            isinstance(self.min_prominence, int | float) and self.min_prominence >= 1
        ):
            raise DeboilError(f"min_prominence must be None or >= 1, got {self.min_prominence!r}")
        if self.max_flagged_share is not None and not (
            isinstance(self.max_flagged_share, int | float) and 0 < self.max_flagged_share <= 1
        ):
            raise DeboilError(
                f"max_flagged_share must be None or in (0, 1], got {self.max_flagged_share!r}"
            )
        if isinstance(self.protect, str) or isinstance(self.allow, str):
            raise DeboilError("protect and allow must be lists of strings, not a single string")
