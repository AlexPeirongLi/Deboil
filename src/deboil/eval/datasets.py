"""Benchmark loaders. Each downloads from the original source into a local cache."""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from deboil.errors import DeboilError

STARD_BASE = "https://raw.githubusercontent.com/oneal2000/STARD/main/data/"


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    relevant: frozenset[str]


@dataclass(frozen=True)
class Benchmark:
    """A retrieval benchmark: sections with ids, and questions with relevant ids."""

    name: str
    ids: list[str]
    sections: list[str]
    questions: list[Question]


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
