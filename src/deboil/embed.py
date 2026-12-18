"""Shared helpers for embedding documents without their boilerplate."""

from __future__ import annotations

from collections.abc import Sequence

from deboil.model import Deboil


def texts_for_embedding(model: Deboil, texts: Sequence[str]) -> list[str]:
    """Hard text for each document, or the original if nothing but boilerplate is left.

    An empty string would give every all-boilerplate document the same vector, which
    is worse than embedding the original text.
    """
    return [mask.hard_text() or mask.original for mask in model.transform(list(texts))]


def require(module: str, extra: str) -> None:
    """Raise a clear ImportError when an optional framework is missing."""
    raise ImportError(f'{module} is not installed; install it with: pip install "deboil[{extra}]"')
