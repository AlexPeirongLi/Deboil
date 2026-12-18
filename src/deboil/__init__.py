"""deboil: dampen repeated boilerplate wording for search and clustering."""

from importlib.metadata import PackageNotFoundError, version

from deboil.config import Config
from deboil.errors import (
    DeboilError,
    ModelVersionError,
    NotFittedError,
    RulePackError,
    TooFewSectionsError,
)

try:
    __version__ = version("deboil")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = [
    "Config",
    "DeboilError",
    "ModelVersionError",
    "NotFittedError",
    "RulePackError",
    "TooFewSectionsError",
    "__version__",
]
