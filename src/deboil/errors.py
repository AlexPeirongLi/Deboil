"""Exceptions raised by deboil. Every error derives from DeboilError."""


class DeboilError(Exception):
    """Base class for every deboil error."""


class NotFittedError(DeboilError):
    """A model was used before fit() was called."""


class TooFewSectionsError(DeboilError):
    """fit() was given fewer sections than the hard minimum."""


class ModelVersionError(DeboilError):
    """A saved model file has a schema version this release cannot read."""


class RulePackError(DeboilError):
    """A rule pack is missing, malformed, or fails its own examples or tests."""
