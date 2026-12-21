"""Command-line interface: ``deboil scan | clean | fit | search | check | allow``.

Exit codes: 0 OK, 1 error, 2 wrong usage, 3 ``--fail-above`` limit passed.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, TextIO

import typer
import yaml
from rich.console import Console
from rich.table import Table

from deboil.choose import choose_mode, guess_mode, read_examples
from deboil.errors import DeboilError
from deboil.io import Section, read_documents, split_documents
from deboil.mask import Mask
from deboil.model import Deboil, DeboilWarning
from deboil.protect import builtin_pack_names, load_rulepack, load_rulepacks
from deboil.report import ScanReport, build_scan_report, render_html
from deboil.score import SoftBM25

EXIT_ERROR = 1
EXIT_LIMIT = 3
MIN_SECTIONS_WARNING = 20

app = typer.Typer(
    help="Find repeated boilerplate wording and stop it from confusing search and clustering.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
errors = Console(stderr=True)

PathArgument = Annotated[Path, typer.Argument(help="Folder of .txt/.md, a .jsonl or a .csv file.")]
ModelOption = Annotated[
    Path | None, typer.Option("--model", help="Use a model saved by 'deboil fit'.")
]
ProtectOption = Annotated[
    list[str] | None,
    typer.Option("--protect", help="Rule pack name or .yaml file; repeat for several."),
]
SplitOption = Annotated[
    str,
    typer.Option(help="none, paragraph, heading, article or regex:PATTERN."),
]
TextFieldOption = Annotated[str, typer.Option(help="Text field in .jsonl input.")]
CountByOption = Annotated[
    str,
    typer.Option(help="section or document: count each repeated run once per section or per file."),
]
ColumnOption = Annotated[str, typer.Option(help="Text column in .csv input.")]
ProminenceOption = Annotated[
    str,
    typer.Option(
        help="With automatic detection, how sharply the repeated template must stand out "
        "(default 2), or 'off' to flag the most common repeat even without a clear template."
    ),
]
TemplatesOption = Annotated[
    bool,
    typer.Option(
        "--templates",
        help="The documents share a template (NDAs, leases, forms): always treat the "
        "most common repeat as boilerplate. Helps pick the right document, not the passage.",
    ),
]
MaxFlaggedOption = Annotated[
    str,
    typer.Option(
        help="With automatic detection, the largest share of tokens that may be flagged "
        "(0 to 1), or 'off'."
    ),
]


def main() -> None:
    app()


@contextmanager
def _warnings_to_console() -> Iterator[None]:
    """Show model warnings as short console lines instead of Python warning text."""

    def show(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: TextIO | None = None,
        line: str | None = None,
    ) -> None:
        if issubclass(category, DeboilWarning):
            errors.print(f"[yellow]warning:[/yellow] {message}")
        else:
            original(message, category, filename, lineno, file, line)

    with warnings.catch_warnings():
        original = warnings.showwarning
        warnings.simplefilter("always", DeboilWarning)
        # _load prints its own message for small collections.
        warnings.filterwarnings("ignore", r"only \d+ sections", DeboilWarning)
        warnings.showwarning = show
        yield


@app.callback()
def _setup(context: typer.Context) -> None:
    context.with_resource(_warnings_to_console())


def _load(
    path: Path,
    model_path: Path | None,
    protect: list[str] | None,
    split: str,
    text_field: str,
    column: str,
    count_by: str = "section",
    max_flagged_share: str = "off",
    min_prominence: str = "2",
    templates: bool = False,
) -> tuple[Deboil, list[Section]]:
    if count_by not in ("section", "document"):
        raise DeboilError(f"--count-by must be section or document, got {count_by!r}")
    if model_path is not None:
        model = Deboil.load(model_path)
    else:
        settings: dict[str, Any] = {
            "max_flagged_share": _parse_number(max_flagged_share, "--max-flagged-share"),
            "min_prominence": _parse_number(min_prominence, "--min-prominence"),
        }
        if templates:
            settings.update(min_prominence=None, max_flagged_share=None)
        if protect:
            settings["protect"] = protect
        model = Deboil(**settings)
    documents = read_documents(path, text_field=text_field, column=column)
    sections = split_documents(documents, split, model.rules)
    if len(sections) < MIN_SECTIONS_WARNING:
        errors.print(
            f"[yellow]warning:[/yellow] only {len(sections)} sections; "
            f"results are unreliable below {MIN_SECTIONS_WARNING}"
        )
    if model_path is None:
        document_ids = (
            [section.document_id for section in sections] if count_by == "document" else None
        )
        model.fit([section.text for section in sections], document_ids)
    return model, sections


def _parse_number(text: str, option: str) -> float | None:
    if text.lower() == "off":
        return None
    try:
        return float(text)
    except ValueError:
        raise DeboilError(f"{option} must be a number or 'off', got {text!r}") from None


def _fail(error: DeboilError) -> typer.Exit:
    errors.print(f"[red]error:[/red] {error}")
    return typer.Exit(EXIT_ERROR)


@app.command()
def scan(
    path: PathArgument,
    output_format: Annotated[
        str, typer.Option("--format", help="terminal, json or html.")
    ] = "terminal",
    out: Annotated[Path | None, typer.Option(help="Write the report to this file.")] = None,
    fail_above: Annotated[
        float | None,
        typer.Option(help="Exit with code 3 if the mean boilerplate share is above this."),
    ] = None,
    redact: Annotated[bool, typer.Option(help="Show only phrases and counts.")] = False,
    top: Annotated[int, typer.Option(help="Rows to show per table.")] = 10,
    model_path: ModelOption = None,
    protect: ProtectOption = None,
    split: SplitOption = "none",
    text_field: TextFieldOption = "text",
    column: ColumnOption = "text",
    count_by: CountByOption = "section",
    max_flagged_share: MaxFlaggedOption = "off",
    min_prominence: ProminenceOption = "2",
    templates: TemplatesOption = False,
) -> None:
    """Report the boilerplate in a collection."""
    if output_format not in ("terminal", "json", "html"):
        raise typer.BadParameter("use terminal, json or html", param_hint="--format")
    if output_format == "html" and out is None:
        raise typer.BadParameter("--format html needs --out FILE", param_hint="--out")
    try:
        model, sections = _load(
            path,
            model_path,
            protect,
            split,
            text_field,
            column,
            count_by,
            max_flagged_share,
            min_prominence,
            templates,
        )
        texts = [section.text for section in sections]
        masks = model.transform(texts)
        report = build_scan_report(model, texts, [section.id for section in sections], masks)
    except DeboilError as error:
        raise _fail(error) from error

    if output_format == "html" and out is not None:
        page = render_html(report, masks, redact=redact, title=f"deboil scan: {path.name}")
        out.write_text(page, encoding="utf-8")
        errors.print(f"wrote {out}")
    elif output_format == "json":
        text = json.dumps(report.to_dict(redact=redact), ensure_ascii=False, indent=2)
        if out is None:
            typer.echo(text)
        else:
            out.write_text(text + "\n", encoding="utf-8")
    else:
        _print_report(report, top, redact)

    if fail_above is not None and report.mean_share > fail_above:
        errors.print(
            f"mean boilerplate share {report.mean_share:.1%} is above the limit {fail_above:.1%}"
        )
        raise typer.Exit(EXIT_LIMIT)


def _print_report(report: ScanReport, top: int, redact: bool) -> None:
    console.print(
        f"[bold]{report.section_count}[/bold] sections, "
        f"[bold]{report.affected_sections}[/bold] with boilerplate, "
        f"mean share [bold]{report.mean_share:.1%}[/bold]"
    )
    console.print(f"threshold {report.threshold} sections ({report.threshold_reason})")
    for warning in report.warnings:
        console.print(f"[yellow]warning:[/yellow] {warning}")

    families = Table(title="Phrase families", show_lines=False)
    families.add_column("sections", justify="right")
    families.add_column("phrase")
    families.add_column("variants", justify="right")
    for family in report.families[:top]:
        families.add_row(str(len(family.sections)), family.main, str(len(family.variants)))
    console.print(families)

    if report.confusable_pairs:
        pairs = Table(title="Confusable pairs (similarity with and without boilerplate)")
        pairs.add_column("sections")
        pairs.add_column("with", justify="right")
        pairs.add_column("without", justify="right")
        for pair in report.confusable_pairs[:top]:
            first = report.section_ids[pair.first]
            second = report.section_ids[pair.second]
            pairs.add_row(
                f"{first} / {second}",
                f"{pair.plain_similarity:.2f}",
                f"{pair.content_similarity:.2f}",
            )
        console.print(pairs)

    table = Table(title="Sections by boilerplate share")
    table.add_column("id")
    table.add_column("share", justify="right")
    if not redact:
        table.add_column("content text")
    for section in report.sections[:top]:
        row = [section.id, f"{section.boilerplate_share:.0%}"]
        if not redact:
            row.append(_shorten(section.hard_text, 60))
        table.add_row(*row)
    console.print(table)


@app.command()
def clean(
    path: PathArgument,
    out: Annotated[Path, typer.Option(help="Output .jsonl file or folder for .txt files.")],
    model_path: ModelOption = None,
    protect: ProtectOption = None,
    split: SplitOption = "none",
    text_field: TextFieldOption = "text",
    column: ColumnOption = "text",
    count_by: CountByOption = "section",
    max_flagged_share: MaxFlaggedOption = "off",
    min_prominence: ProminenceOption = "2",
    templates: TemplatesOption = False,
) -> None:
    """Write text without boilerplate, for clustering and embeddings (never for the LLM)."""
    try:
        model, sections = _load(
            path,
            model_path,
            protect,
            split,
            text_field,
            column,
            count_by,
            max_flagged_share,
            min_prominence,
            templates,
        )
        masks = model.transform([section.text for section in sections])
    except DeboilError as error:
        raise _fail(error) from error
    if out.suffix.lower() == ".jsonl":
        with out.open("w", encoding="utf-8") as handle:
            for section, mask in zip(sections, masks, strict=True):
                handle.write(json.dumps(_clean_row(section, mask), ensure_ascii=False) + "\n")
    else:
        out.mkdir(parents=True, exist_ok=True)
        for number, (section, mask) in enumerate(zip(sections, masks, strict=True)):
            name = f"{number:05d}_{_safe_name(section.id)}.txt"
            (out / name).write_text(mask.hard_text() + "\n", encoding="utf-8")
    errors.print(f"wrote {len(sections)} sections to {out}")


def _clean_row(section: Section, mask: Mask) -> dict[str, object]:
    return {
        "id": section.id,
        "text": section.text,
        "hard_text": mask.hard_text(),
        "share": round(mask.boilerplate_share, 4),
        "spans": [list(span) for span, flag in zip(mask.spans, mask.flags, strict=True) if flag],
    }


@app.command()
def fit(
    path: PathArgument,
    model_path: Annotated[Path, typer.Option("--model", help="Where to save the model.")],
    protect: ProtectOption = None,
    split: SplitOption = "none",
    text_field: TextFieldOption = "text",
    column: ColumnOption = "text",
    count_by: CountByOption = "section",
    max_flagged_share: MaxFlaggedOption = "off",
    min_prominence: ProminenceOption = "2",
    templates: TemplatesOption = False,
) -> None:
    """Learn the boilerplate of a collection and save the model."""
    try:
        model, sections = _load(
            path,
            None,
            protect,
            split,
            text_field,
            column,
            count_by,
            max_flagged_share,
            min_prominence,
            templates,
        )
        model.save(model_path)
    except DeboilError as error:
        raise _fail(error) from error
    errors.print(
        f"fitted on {len(sections)} sections: {len(model.boilerplate)} boilerplate runs, "
        f"threshold {model.threshold}; saved to {model_path}"
    )


@app.command()
def search(
    path: PathArgument,
    query: Annotated[str, typer.Argument(help="The question.")],
    k: Annotated[int, typer.Option("-k", help="Number of results.")] = 3,
    compare: Annotated[bool, typer.Option(help="Show plain BM25 side by side.")] = False,
    preview: Annotated[str, typer.Option(help="content or original.")] = "content",
    model_path: ModelOption = None,
    protect: ProtectOption = None,
    split: SplitOption = "none",
    text_field: TextFieldOption = "text",
    column: ColumnOption = "text",
    count_by: CountByOption = "section",
    max_flagged_share: MaxFlaggedOption = "off",
    min_prominence: ProminenceOption = "2",
    templates: TemplatesOption = False,
    document_weight: Annotated[
        float | None,
        typer.Option(
            help="How much the whole input file's score counts next to the section's "
            "(0 = off; default 2 with --templates, otherwise 0)."
        ),
    ] = None,
) -> None:
    """Search with soft BM25, optionally next to plain BM25."""
    if preview not in ("content", "original"):
        raise typer.BadParameter("use content or original", param_hint="--preview")
    try:
        model, sections = _load(
            path,
            model_path,
            protect,
            split,
            text_field,
            column,
            count_by,
            max_flagged_share,
            min_prominence,
            templates,
        )
        texts = [section.text for section in sections]
        masks = model.transform(texts)
        documents = [section.document_id for section in sections]
        if document_weight is None:
            document_weight = 2.0 if templates else 0.0
        # With document scores, the template picks the document and passages
        # inside it are ranked on their full wording.
        section_weight = 1.0 if templates and document_weight > 0 else None
        soft = (
            SoftBM25(model, document_weight=document_weight, section_weight=section_weight)
            .index_masks(masks, documents=documents)
            .search(query, k)
        )
        plain = (
            SoftBM25(model, weight=1.0, document_weight=document_weight)
            .index_masks(masks, documents=documents)
            .search(query, k)
            if compare
            else None
        )
    except DeboilError as error:
        raise _fail(error) from error

    def cell(position: int, score: float) -> str:
        mask = masks[position]
        if preview == "content":
            text = mask.hard_text()
            marker = f" [dim]\\[+{mask.boilerplate_share:.0%} boilerplate][/dim]"
        else:
            text, marker = mask.original, ""
        return f"[bold]{sections[position].id}[/bold] {score:.2f}{marker}\n{_shorten(text, 80)}"

    table = Table(title=f"query: {query}", show_lines=True)
    if plain is not None:
        table.add_column("plain BM25")
    table.add_column("deboil (soft)")
    for rank in range(len(soft)):
        row = [cell(plain[rank].position, plain[rank].score)] if plain is not None else []
        row.append(cell(soft[rank].position, soft[rank].score))
        table.add_row(*row)
    console.print(table)


@app.command()
def check(
    path: PathArgument,
    examples: Annotated[
        Path | None,
        typer.Option(
            help='Example questions, .jsonl: {"question": ..., "relevant": [section or file ids]}.'
        ),
    ] = None,
    questions: Annotated[
        Path | None,
        typer.Option(help="Questions without answers, one per line: a rougher guess."),
    ] = None,
    k: Annotated[int, typer.Option("-k", help="Results per question to look at.")] = 10,
    protect: ProtectOption = None,
    split: SplitOption = "none",
    text_field: TextFieldOption = "text",
    column: ColumnOption = "text",
) -> None:
    """Try plain search and --templates on your example questions and say which to use."""
    if examples is not None and questions is not None:
        raise typer.BadParameter(
            "give --examples or --questions, not both", param_hint="--examples"
        )
    try:
        settings: dict[str, Any] = {"protect": protect} if protect else {}
        rules = Deboil(**settings).rules
        sections = split_documents(
            read_documents(path, text_field=text_field, column=column), split, rules
        )
        if questions is not None:
            lines = _read_lines(questions)
            guess = guess_mode(
                [section.text for section in sections],
                [section.document_id for section in sections],
                lines,
            )
            console.print(
                f"{guess.naming_rate:.0%} of {guess.questions} questions name a document."
            )
            if guess.mode == "templates":
                console.print("[bold]Try --templates[/bold]; confirm with --examples if you can.")
            else:
                console.print("[bold]Keep plain search[/bold] (the default) for this collection.")
            return
        if examples is None:
            raise typer.BadParameter("give --examples or --questions", param_hint="--examples")
        choice = choose_mode(
            [section.text for section in sections],
            read_examples(examples),
            ids=[section.id for section in sections],
            documents=[section.document_id for section in sections],
            k=k,
            protect=protect,
        )
    except DeboilError as error:
        raise _fail(error) from error
    table = Table(title=f"{choice.examples} example questions, top {choice.k} results")
    table.add_column("mode")
    table.add_column("answers found", justify="right")
    table.add_row("plain search", f"{choice.plain_score:.1%}")
    table.add_row("--templates", f"{choice.templates_score:.1%}")
    console.print(table)
    console.print(f"template mode won {choice.wins}, lost {choice.losses}, tied {choice.ties}")
    if choice.mode == "templates":
        console.print("[bold]Use --templates[/bold] for this collection.")
    else:
        console.print("[bold]Keep plain search[/bold] (the default) for this collection.")


def _read_lines(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise DeboilError(f"cannot read {path}: {error}") from error
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise DeboilError(f"{path} has no questions")
    return lines


@app.command()
def allow(
    phrase: Annotated[str, typer.Argument(help="Phrase that must never be hidden.")],
    pack: Annotated[Path, typer.Option(help="Your rule pack .yaml (created if missing).")],
) -> None:
    """Add a phrase to the allow list of your rule pack."""
    try:
        if pack.exists():
            data = yaml.safe_load(pack.read_text(encoding="utf-8")) or {}
        else:
            data = {"name": pack.stem, "version": 1}
        if not isinstance(data, dict):
            raise DeboilError(f"{pack} is not a rule pack")
        phrases = data.setdefault("allow", [])
        if phrase not in phrases:
            phrases.append(phrase)
        text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
        pack.write_text(text, encoding="utf-8")
        load_rulepack(str(pack))
    except (DeboilError, yaml.YAMLError) as error:
        raise _fail(DeboilError(str(error))) from error
    errors.print(f"{pack}: {len(phrases)} allowed phrases")


@app.command()
def packs() -> None:
    """List the built-in rule packs."""
    for pack in load_rulepacks(builtin_pack_names()).packs:
        console.print(f"[bold]{pack.name}[/bold]  {pack.description.strip()}")


def _shorten(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _safe_name(identifier: str) -> str:
    cleaned = "".join(character if character.isalnum() else "_" for character in identifier)
    return cleaned[:40] or "section"
