"""Choose between plain search and template mode from a few example questions.

Whether repeated wording is noise or signal depends on what people ask, not on
the text: the same wording is noise between look-alike NDAs and signal between
articles of one law. So the choice is made on example questions with known
answers. Both modes search the collection; template mode is chosen only if its
mean gain over plain search is more than one standard error above zero.
"""

from __future__ import annotations

import json
import math
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from deboil.errors import DeboilError
from deboil.model import Deboil, DeboilWarning
from deboil.score import SoftBM25
from deboil.score.bm25 import query_tokens
from deboil.tokenize import HAN_RUN

MIN_STANDARD_ERRORS = 1.0
RECOMMENDED_EXAMPLES = 50

Mode = Literal["plain", "templates"]


@dataclass(frozen=True)
class Example:
    """A question and the ids of the sections (or documents) that answer it."""

    question: str
    relevant: tuple[str, ...]


@dataclass(frozen=True)
class ModeChoice:
    """The chosen mode and the comparison behind it.

    Scores are the mean share of relevant ids found in the top ``k`` results.
    """

    mode: Mode
    examples: int
    k: int
    plain_score: float
    templates_score: float
    wins: int
    losses: int
    ties: int

    @property
    def reason(self) -> str:
        compared = (
            f"on {self.examples} examples, template mode found {self.templates_score:.1%} "
            f"of the answers in the top {self.k} against {self.plain_score:.1%} for plain "
            f"search; it won {self.wins}, lost {self.losses} and tied {self.ties}"
        )
        if self.mode == "templates":
            return f"use template mode: {compared}"
        return f"keep plain search: {compared}"


def read_examples(path: str | Path) -> list[Example]:
    """Read example questions from .jsonl: one {"question": ..., "relevant": [...]} per line."""
    location = Path(path)
    try:
        lines = location.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise DeboilError(f"cannot read {location}: {error}") from error
    examples: list[Example] = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise DeboilError(f"{location}:{line_number}: invalid JSON: {error}") from error
        question = row.get("question") if isinstance(row, dict) else None
        relevant = row.get("relevant") if isinstance(row, dict) else None
        if isinstance(relevant, str):
            relevant = [relevant]
        if not isinstance(question, str) or not isinstance(relevant, list) or not relevant:
            raise DeboilError(
                f'{location}:{line_number}: need "question" (text) and "relevant" (a list of ids)'
            )
        examples.append(Example(question, tuple(str(item) for item in relevant)))
    return examples


NAMING_RATE_THRESHOLD = 0.5
MAX_NAMING_DOCUMENTS = 2
MIN_NAMING_SECTIONS = 2


@dataclass(frozen=True)
class ModeGuess:
    """A rough choice from questions without answers: do they name a document?"""

    mode: Mode
    questions: int
    naming_rate: float

    @property
    def reason(self) -> str:
        share = f"{self.naming_rate:.0%} of {self.questions} questions name a document"
        if self.mode == "templates":
            return f"try template mode: {share}"
        return f"keep plain search: only {share}"


def guess_mode(
    sections: Sequence[str], documents: Sequence[str], questions: Sequence[str]
) -> ModeGuess:
    """Guess the mode from questions without answers.

    A question names a document when it contains a word (letters only, longer than
    two characters) that appears in no more than two documents and in at least two
    sections of one of them, like a party name. A rare word found in one section
    only points to a passage, not a document. In Chinese, character pairs count as
    words. Template mode helps when most questions name a document: they say which
    of the look-alike documents they mean. Matched the measured outcome on twelve
    question sets from ten collections (NDAs, CUAD, MAUD, LegalBench-RAG help;
    statutes, privacy policies, 10-K filings, news, Wikipedia do not). Legal and
    news sets that do not need it stayed at or below 16%, but Chinese statutes
    reached 32% and Wikipedia 48%, and no Chinese collection that needs template
    mode was available to test. Prefer ``choose_mode``
    when you have answers. Use 50 or more questions: with 20, a sample from the
    collection closest to the line got the full set's answer 87% of the time.
    """
    if not questions:
        raise DeboilError("guess_mode() needs at least one question")
    if len(documents) != len(sections):
        raise DeboilError(f"{len(documents)} document names for {len(sections)} sections")
    if len(questions) < RECOMMENDED_EXAMPLES:
        warnings.warn(
            f"only {len(questions)} questions; with fewer than {RECOMMENDED_EXAMPLES} the "
            "guess can go either way on collections near the line",
            DeboilWarning,
            stacklevel=2,
        )
    if len(set(documents)) == len(documents):
        return ModeGuess("plain", len(questions), 0.0)
    section_counts: dict[str, Counter[str]] = {}
    for section, document in zip(sections, documents, strict=True):
        for word in set(query_tokens(section)):
            section_counts.setdefault(word, Counter())[document] += 1

    def names_a_document(word: str) -> bool:
        counts = section_counts.get(word)
        if not counts or len(counts) > MAX_NAMING_DOCUMENTS:
            return False
        return max(counts.values()) >= MIN_NAMING_SECTIONS

    named = 0
    for question in questions:
        words = [word for word in query_tokens(question) if _can_name(word)]
        if any(names_a_document(word) for word in words):
            named += 1
    rate = named / len(questions)
    mode: Mode = "templates" if rate >= NAMING_RATE_THRESHOLD else "plain"
    return ModeGuess(mode, len(questions), rate)


def _can_name(word: str) -> bool:
    """Words of three or more letters, or Chinese character pairs (the scoring tokens there)."""
    if not word.isalpha():
        return False
    return len(word) > 2 or (len(word) == 2 and HAN_RUN.fullmatch(word) is not None)


def decide(differences: Sequence[float]) -> Mode:
    """Template mode only if its mean gain is more than one standard error above zero.

    ``differences`` holds template score minus plain score for each example. Weighing
    the size of the gains, not just counting wins, matters: on fresh BSARD questions a
    win count let a few lucky examples through and cost four times as much.
    """
    count = len(differences)
    if count < 2:
        return "plain"
    mean = sum(differences) / count
    if mean <= 0:
        return "plain"
    variance = sum((difference - mean) ** 2 for difference in differences) / (count - 1)
    standard_error = math.sqrt(variance / count)
    if standard_error == 0 or mean > MIN_STANDARD_ERRORS * standard_error:
        return "templates"
    return "plain"


def choose_mode(
    sections: Sequence[str],
    examples: Sequence[Example],
    ids: Sequence[str] | None = None,
    documents: Sequence[str] | None = None,
    k: int = 10,
    protect: list[str] | None = None,
) -> ModeChoice:
    """Compare plain search with template mode on ``examples`` and pick one.

    ``ids`` names each section (default: its position as a string). An example's
    relevant id matches a section with that id or, when ``documents`` is given, a
    section of the document with that name. With ``documents``, template mode also
    scores whole documents, as ``deboil search --templates`` does. Label examples
    at the level you need: template mode can find the right document while ranking
    its passages worse, so document labels may recommend it where passages lose.

    Measured on fresh questions with 50 examples: CUAD and MAUD kept 96% and 93% of
    template mode's gain, while on BSARD and PrivacyQA, where template mode hurts,
    the expected cost fell from -0.047 and -0.005 to -0.001.
    """
    if not examples:
        raise DeboilError("choose_mode() needs at least one example question")
    if k < 1:
        raise DeboilError(f"k must be at least 1, got {k}")
    names = list(ids) if ids is not None else [str(position) for position in range(len(sections))]
    if len(names) != len(sections):
        raise DeboilError(f"{len(names)} ids for {len(sections)} sections")
    if documents is not None and len(documents) != len(sections):
        raise DeboilError(f"{len(documents)} document names for {len(sections)} sections")
    known = set(names) | set(documents or ())
    unknown = sorted({item for example in examples for item in example.relevant} - known)
    if unknown:
        raise DeboilError(f"example answers name unknown sections or documents: {unknown[:5]}")
    if len(examples) < RECOMMENDED_EXAMPLES:
        warnings.warn(
            f"only {len(examples)} examples; with fewer than {RECOMMENDED_EXAMPLES} the "
            "choice can go either way on collections where the two modes are close",
            DeboilWarning,
            stacklevel=2,
        )

    settings: dict[str, Any] = {"protect": protect} if protect else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeboilWarning)
        plain_model = Deboil(**settings).fit(sections)
        template_model = Deboil.for_templates(**settings).fit(sections)
    plain = SoftBM25(plain_model, weight=1.0).index_masks(plain_model.transform(sections))
    template = SoftBM25(
        template_model,
        section_weight=1.0 if documents is not None else None,
        document_weight=2.0 if documents is not None else 0.0,
    ).index_masks(template_model.transform(sections), documents=documents)

    def found(engine: SoftBM25, example: Example) -> float:
        hits = engine.search(example.question, k)
        matched: set[str] = set()
        for hit in hits:
            matched.add(names[hit.position])
            if documents is not None:
                matched.add(documents[hit.position])
        relevant = set(example.relevant)
        return len(relevant & matched) / len(relevant) if relevant else 0.0

    plain_scores = [found(plain, example) for example in examples]
    template_scores = [found(template, example) for example in examples]
    differences = [
        after - before for before, after in zip(plain_scores, template_scores, strict=True)
    ]
    return ModeChoice(
        mode=decide(differences),
        examples=len(examples),
        k=k,
        plain_score=sum(plain_scores) / len(examples),
        templates_score=sum(template_scores) / len(examples),
        wins=sum(1 for difference in differences if difference > 0),
        losses=sum(1 for difference in differences if difference < 0),
        ties=sum(1 for difference in differences if difference == 0),
    )
