"""Benchmark loaders. Each downloads from the original source into a local cache."""

from __future__ import annotations

import json
import os
import random
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deboil.errors import DeboilError

STARD_BASE = "https://raw.githubusercontent.com/oneal2000/STARD/main/data/"
LEGALBENCH_SUBSETS = ("privacy_qa", "contractnli", "maud", "cuad")
LEGALBENCH_MINI_SIZE = 194

# A character range of one source document: (document, start, end).
Location = tuple[str, int, int]


@dataclass(frozen=True)
class Question:
    """A question, the ids of its relevant sections and, for span benchmarks, its answer spans."""

    id: str
    text: str
    relevant: frozenset[str]
    spans: tuple[Location, ...] = ()
    group: str = ""


@dataclass(frozen=True)
class Benchmark:
    """A retrieval benchmark: sections with ids, and questions with relevant ids.

    Span benchmarks also give each section's location in its source document, so
    character recall can be measured.
    """

    name: str
    ids: list[str]
    sections: list[str]
    questions: list[Question]
    locations: list[Location] = field(default_factory=list)


def cache_folder() -> Path:
    """Where downloads are kept: ``$DEBOIL_CACHE`` or ``~/.cache/deboil``."""
    configured = os.environ.get("DEBOIL_CACHE")
    return Path(configured) if configured else Path.home() / ".cache" / "deboil"


def download(url: str, target: Path) -> Path:
    """Fetch ``url`` to ``target`` unless it is already there."""
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=300) as response, partial.open("wb") as handle:
            while chunk := response.read(1 << 20):
                handle.write(chunk)
    except OSError as error:
        partial.unlink(missing_ok=True)
        raise DeboilError(f"cannot download {url}: {error}") from error
    partial.rename(target)
    return target


def load_stard(split: str = "dev", with_names: bool = False) -> Benchmark:
    """STARD, Chinese statute retrieval (github.com/oneal2000/STARD).

    ``split`` is the official ``dev`` or ``train`` question list. The corpus is all
    55,348 articles. With ``with_names``, each article starts with its law's name.
    """
    if split not in ("dev", "train"):
        raise DeboilError(f'split must be "dev" or "train", got {split!r}')
    folder = cache_folder() / "stard"
    corpus = download(STARD_BASE + "corpus.jsonl", folder / "corpus.jsonl")
    queries = download(STARD_BASE + "queries.json", folder / "queries.json")
    split_file = download(STARD_BASE + f"example/{split}.query.txt", folder / f"{split}.query.txt")

    ids: list[str] = []
    sections: list[str] = []
    for line in corpus.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        content = record["content"].replace("\\n", "\n")  # the corpus stores a literal \n
        ids.append(str(record["id"]))
        sections.append(f"{record['name']}\n{content}" if with_names else content)

    wanted = {
        line.split("\t", 1)[0].strip()
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    questions = [
        Question(str(record["query_id"]), record["问题"], frozenset(map(str, record["match_id"])))
        for record in json.loads(queries.read_text(encoding="utf-8"))
        if str(record["query_id"]) in wanted
        and isinstance(record["问题"], str)
        and record["match_id"]
    ]
    return Benchmark(f"STARD {split}", ids, sections, questions)


def load_legalbench_rag(
    folder: str | Path, chunking: str = "naive", chunk_size: int = 500
) -> Benchmark:
    """LegalBench-RAG-mini from a local copy of the official data.

    Download the data linked from github.com/zeroentropy-ai/legalbenchrag and pass
    the folder that holds ``benchmarks/`` and ``corpus/``. The mini sample takes 194
    questions per subset with the official seeded shuffle; the corpus is the
    documents those questions use. ``chunking`` is ``naive`` (fixed slices) or
    ``rcts`` (the official recursive splitter; needs ``deboil[eval]``). Every answer
    span is checked against its stored text.
    """
    root = Path(folder)
    if not (root / "benchmarks").is_dir() or not (root / "corpus").is_dir():
        raise DeboilError(f"{root} needs the official benchmarks/ and corpus/ folders")
    files = _corpus_files(root / "corpus")
    documents: dict[str, str] = {}
    questions: list[Question] = []
    for subset in LEGALBENCH_SUBSETS:
        data = json.loads((root / "benchmarks" / f"{subset}.json").read_text(encoding="utf-8"))
        for number, test in enumerate(_mini_sample(data["tests"])):
            spans = []
            for snippet in test["snippets"]:
                name = unicodedata.normalize("NFC", snippet["file_path"])
                if name not in files:
                    raise DeboilError(f"corpus file {name!r} is missing")
                if name not in documents:
                    documents[name] = files[name].read_text(encoding="utf-8")
                start, end = snippet["span"]
                if documents[name][start:end] != snippet["answer"]:
                    raise DeboilError(f"answer span does not match its text in {name!r}")
                spans.append((name, start, end))
            questions.append(
                Question(f"{subset}-{number}", test["query"], frozenset(), tuple(spans), subset)
            )

    locations: list[Location] = []
    sections: list[str] = []
    for name in sorted(documents):
        position = 0
        for piece in _chunk(documents[name], chunking, chunk_size):
            locations.append((name, position, position + len(piece)))
            sections.append(piece)
            position += len(piece)
    ids = [f"{name}:{start}" for name, start, _ in locations]
    questions = [
        Question(
            question.id,
            question.text,
            frozenset(
                section_id
                for section_id, location in zip(ids, locations, strict=True)
                if any(_overlap(location, span) for span in question.spans)
            ),
            question.spans,
            question.group,
        )
        for question in questions
    ]
    return Benchmark(f"LegalBench-RAG-mini ({chunking})", ids, sections, questions, locations)


def _mini_sample(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The official mini sample: a shuffle seeded by each test's first file path."""
    if len(tests) <= LEGALBENCH_MINI_SIZE:
        return tests

    def key(test: dict[str, Any]) -> float:
        random.seed(test["snippets"][0]["file_path"])
        return random.random()

    state = random.getstate()
    try:
        return sorted(tests, key=key)[:LEGALBENCH_MINI_SIZE]
    finally:
        random.setstate(state)


def _corpus_files(folder: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in sorted(folder.rglob("*.txt")):
        relative = unicodedata.normalize("NFC", path.relative_to(folder).as_posix())
        files[relative] = path
        # Some copies store "Name: ..." as "Name_ ..." because ":" is not allowed in file names.
        files.setdefault(relative.replace("_ ", ": "), path)
    return files


def _chunk(text: str, chunking: str, size: int) -> list[str]:
    if chunking == "naive":
        return [text[start : start + size] for start in range(0, len(text), size)]
    if chunking == "rcts":
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError:
            raise DeboilError(
                'chunking="rcts" needs langchain-text-splitters: pip install "deboil[eval]"'
            ) from None
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", "!", "?", ".", ":", ";", ",", " ", ""],
            chunk_size=size,
            chunk_overlap=0,
            length_function=len,
            is_separator_regex=False,
            strip_whitespace=False,
        )
        pieces: list[str] = splitter.split_text(text)
        if "".join(pieces) != text:
            raise DeboilError("the splitter changed the text")
        return pieces
    raise DeboilError(f'chunking must be "naive" or "rcts", got {chunking!r}')


def _overlap(first: Location, second: Location) -> bool:
    return first[0] == second[0] and max(first[1], second[1]) < min(first[2], second[2])
