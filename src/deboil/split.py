"""Split a document into sections at rule-pack ``split`` patterns (第X条, Artigo X.º)."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

from deboil.normalise import normalise
from deboil.protect import Rule


def split_by_rules(text: str, rules: Sequence[Rule]) -> list[str]:
    """Cut ``text`` where any split rule matches; each heading starts its section.

    Patterns match the NFKC text, like every rule. Text before the first heading becomes
    its own section. Blank sections are dropped and surrounding whitespace is stripped.
    """
    normalised = normalise(text)
    starts = sorted(
        {
            normalised.starts[match.start()]
            for rule in rules
            for match in rule.pattern.finditer(normalised.cased)
            if match.end() > match.start()
        }
    )
    boundaries = [0, *[start for start in starts if start > 0], len(text)]
    pieces = (text[left:right].strip() for left, right in pairwise(boundaries))
    return [piece for piece in pieces if piece]
