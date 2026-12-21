"""deboil: dampen repeated boilerplate wording for search and clustering."""

from importlib.metadata import PackageNotFoundError, version

from deboil.choose import Example, ModeChoice, ModeGuess, choose_mode, guess_mode
from deboil.config import Config
from deboil.errors import (
    DeboilError,
    ModelVersionError,
    NotFittedError,
    RulePackError,
    TooFewSectionsError,
)
from deboil.mask import Mask
from deboil.model import Deboil, DeboilWarning
from deboil.phrases import PhraseFamily, phrase_families
from deboil.protect import RulePackWarning, builtin_pack_names, load_rulepacks
from deboil.report import ScanReport
from deboil.score import Hit, SoftBM25
from deboil.score.fusion import reciprocal_rank_fusion
from deboil.similarity import ConfusablePair, confusable_pairs, similarity_matrix

try:
    __version__ = version("deboil")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"


def hard_text(model: Deboil, sections: list[str]) -> list[str]:
    """Sections without boilerplate, for embeddings and clustering. Never for the LLM."""
    return [mask.hard_text() for mask in model.transform(sections)]


__all__ = [
    "Config",
    "ConfusablePair",
    "Deboil",
    "DeboilError",
    "DeboilWarning",
    "Example",
    "Hit",
    "Mask",
    "ModeChoice",
    "ModeGuess",
    "ModelVersionError",
    "NotFittedError",
    "PhraseFamily",
    "RulePackError",
    "RulePackWarning",
    "ScanReport",
    "SoftBM25",
    "TooFewSectionsError",
    "__version__",
    "builtin_pack_names",
    "choose_mode",
    "confusable_pairs",
    "guess_mode",
    "hard_text",
    "load_rulepacks",
    "phrase_families",
    "reciprocal_rank_fusion",
    "similarity_matrix",
]
