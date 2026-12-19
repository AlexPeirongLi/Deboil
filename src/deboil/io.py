"""Reading collections from disk and splitting documents into sections."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import regex

from deboil.errors import DeboilError
from deboil.protect import Rule, RuleSet
from deboil.split import split_by_rules

TEXT_SUFFIXES = (".txt", ".md")
# Read through optional packages: pip install "deboil[pdf]" or "deboil[docx]".
OFFICE_SUFFIXES = (".pdf", ".docx")
PARAGRAPH_BREAK = regex.compile(r"\n\s*\n")
MARKDOWN_HEADING = regex.compile(r"(?m)^#{1,6}\s")


@dataclass(frozen=True)
class Section:
    id: str
    text: str
    document: str = ""

    @property
    def document_id(self) -> str:
        """The document this section came from (its own id if it was not split)."""
        return self.document or self.id


def read_documents(
    path: str | Path, *, text_field: str = "text", column: str = "text"
) -> list[Section]:
    """Read a folder of .txt/.md/.pdf/.docx files, a .jsonl file, a .csv file, or one file.

    Text files are read as UTF-8; a byte-order mark is ignored. PDF pages are
    joined with blank lines, so ``--split paragraph`` keeps pages apart; Word
    paragraphs become lines and headings become Markdown headings, so
    ``--split heading`` works on them.
    """
    location = Path(path)
    if location.is_dir():
        suffixes = TEXT_SUFFIXES + OFFICE_SUFFIXES
        files = sorted(file for file in location.rglob("*") if file.suffix.lower() in suffixes)
        files = [file for file in files if not file.name.startswith("~$")]  # Word lock files
        if not files:
            raise DeboilError(f"no .txt, .md, .pdf or .docx files in {location}")
        return [Section(file.relative_to(location).as_posix(), _read_file(file)) for file in files]
    if not location.exists():
        raise DeboilError(f"{location} does not exist")
    suffix = location.suffix.lower()
    if suffix == ".jsonl":
        return _read_jsonl(location, text_field)
    if suffix == ".csv":
        return _read_csv(location, column)
    return [Section(location.name, _read_file(location))]


def split_documents(documents: Sequence[Section], mode: str, rules: RuleSet) -> list[Section]:
    """Split each document into sections.

    ``mode`` is ``none``, ``paragraph``, ``heading`` (Markdown headings), ``article``
    (the rule packs' split patterns) or ``regex:PATTERN``. Section ids get a
    ``#number`` suffix when a document is split into more than one piece.
    """
    split_rules = _split_rules(mode, rules)
    if split_rules is None:
        return list(documents)
    sections: list[Section] = []
    for document in documents:
        if mode == "paragraph":
            pieces = [piece.strip() for piece in PARAGRAPH_BREAK.split(document.text)]
            pieces = [piece for piece in pieces if piece]
        else:
            pieces = split_by_rules(document.text, split_rules)
        if len(pieces) == 1:
            sections.append(Section(document.id, pieces[0], document.id))
        else:
            sections.extend(
                Section(f"{document.id}#{number}", piece, document.id)
                for number, piece in enumerate(pieces, 1)
            )
    return sections


def _split_rules(mode: str, rules: RuleSet) -> Sequence[Rule] | None:
    if mode == "none":
        return None
    if mode == "paragraph":
        return ()
    if mode == "heading":
        return (Rule("markdown_heading", MARKDOWN_HEADING),)
    if mode == "article":
        if not rules.split:
            raise DeboilError("--split article needs a rule pack with split patterns")
        return rules.split
    if mode.startswith("regex:"):
        try:
            pattern = regex.compile(mode.removeprefix("regex:"), regex.MULTILINE)
        except regex.error as error:
            raise DeboilError(f"invalid split pattern: {error}") from error
        return (Rule("custom", pattern),)
    raise DeboilError(
        f"unknown split mode {mode!r}; use none, paragraph, heading, article or regex:PATTERN"
    )


def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".docx":
        return _read_docx(path)
    return _read_text(path)


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError:
        raise DeboilError(f'reading {path.name} needs pypdf: pip install "deboil[pdf]"') from None
    try:
        pages = [page.extract_text() or "" for page in PdfReader(path).pages]
    except (OSError, PyPdfError, ValueError) as error:
        raise DeboilError(f"cannot read {path}: {error}") from error
    text = "\n\n".join(page.strip() for page in pages if page.strip())
    if not text:
        raise DeboilError(f"{path} has no text layer (scanned PDFs need OCR first)")
    return text


def _read_docx(path: Path) -> str:
    try:
        import docx
        from docx.opc.exceptions import PackageNotFoundError
    except ImportError:
        raise DeboilError(
            f'reading {path.name} needs python-docx: pip install "deboil[docx]"'
        ) from None
    try:
        document = docx.Document(str(path))
    except (OSError, PackageNotFoundError, ValueError, KeyError) as error:
        raise DeboilError(f"cannot read {path}: {error}") from error
    lines: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = paragraph.style.name if paragraph.style is not None else ""
        if style.startswith("Heading"):
            level = style.removeprefix("Heading").strip()
            depth = int(level) if level.isdigit() and 1 <= int(level) <= 6 else 1
            lines.append("")
            lines.append(f"{'#' * depth} {text}")
        elif style == "Title":
            lines.append(f"# {text}")
        else:
            lines.append(text)
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(lines).strip()


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise DeboilError(f"cannot read {path}: {error}") from error


def _read_jsonl(path: Path, text_field: str) -> list[Section]:
    sections: list[Section] = []
    for line_number, line in enumerate(_read_text(path).splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise DeboilError(f"{path}:{line_number}: invalid JSON: {error}") from error
        if not isinstance(row, dict) or not isinstance(row.get(text_field), str):
            raise DeboilError(f"{path}:{line_number}: no text in field {text_field!r}")
        sections.append(Section(str(row.get("id", line_number)), row[text_field]))
    return sections


def _read_csv(path: Path, column: str) -> list[Section]:
    rows = list(csv.DictReader(StringIO(_read_text(path), newline="")))
    if rows and column not in rows[0]:
        raise DeboilError(f"{path}: no column {column!r}; columns: {list(rows[0])}")
    return [
        Section(str(row.get("id") or number), row[column] or "")
        for number, row in enumerate(rows, 1)
    ]
