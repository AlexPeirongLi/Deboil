"""One self-contained, offline HTML file for the scan report."""

from __future__ import annotations

import random
from collections.abc import Sequence
from html import escape

from deboil.mask import Mask
from deboil.report.scan import ScanReport

SIDE_BY_SIDE_LIMIT = 2000
SIDE_BY_SIDE_SAMPLE = 200

STYLE = """
body { font: 15px/1.5 system-ui, sans-serif; margin: 2rem auto; max-width: 70rem; padding: 0 1rem;
       color: #1d1d1f; background: #fff; }
h1 { font-size: 1.6rem; } h2 { font-size: 1.2rem; margin-top: 2rem; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: .35rem .6rem; border-bottom: 1px solid #e5e5e5;
         vertical-align: top; }
td.number { text-align: right; font-variant-numeric: tabular-nums; }
.summary { display: flex; gap: 2rem; flex-wrap: wrap; }
.summary div { background: #f5f5f7; border-radius: 8px; padding: .6rem 1rem; }
.summary b { display: block; font-size: 1.4rem; }
.warning { background: #fff4e5; border-left: 4px solid #f0a030; padding: .4rem .8rem;
           margin: .4rem 0; }
.legend span { margin-right: 1rem; }
.boilerplate { color: #8e8e93; text-decoration: line-through; text-decoration-color: #c7c7cc; }
.protected { background: #dcf5e3; color: #0b6b2b; }
.atomic { background: #e0ecff; color: #0b4ea2; }
.section { border: 1px solid #e5e5e5; border-radius: 8px; padding: .6rem .9rem; margin: .6rem 0; }
.section header { font-size: .85rem; color: #6e6e73; margin-bottom: .3rem; }
.variants { color: #6e6e73; font-size: .9rem; }
@media (prefers-color-scheme: dark) {
  body { color: #f5f5f7; background: #1c1c1e; }
  th, td, .section { border-color: #3a3a3c; }
  .summary div { background: #2c2c2e; }
  .warning { background: #3a2a10; }
  .protected { background: #12391f; color: #8fe3a8; }
  .atomic { background: #10264a; color: #9cc3ff; }
}
"""


def render_html(
    report: ScanReport,
    masks: Sequence[Mask],
    *,
    redact: bool = False,
    title: str = "deboil scan report",
    top: int = 50,
) -> str:
    """Render the report; ``masks`` must be in the same order as ``report.section_ids``."""
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(title)}</title><style>{STYLE}</style></head><body>",
        f"<h1>{escape(title)}</h1>",
        _summary(report),
    ]
    parts += [f'<p class="warning">{escape(warning)}</p>' for warning in report.warnings]
    parts.append(_families(report, top))
    if report.confusable_pairs:
        parts.append(_pairs(report, top))
    parts.append(_sections_table(report, top, redact))
    if not redact:
        parts.append(_side_by_side(report, masks))
    parts.append("</body></html>")
    return "\n".join(parts)


def _summary(report: ScanReport) -> str:
    cells = [
        ("sections", f"{report.section_count:,}"),
        ("with boilerplate", f"{report.affected_sections:,}"),
        ("mean share", f"{report.mean_share:.1%}"),
        ("threshold", f"{report.threshold} sections"),
    ]
    boxes = "".join(f"<div><b>{value}</b>{label}</div>" for label, value in cells)
    return f'<div class="summary">{boxes}</div><p>{escape(report.threshold_reason)}</p>'


def _families(report: ScanReport, top: int) -> str:
    rows = []
    for family in report.families[:top]:
        variants = "".join(
            f'<div class="variants">variant: {escape(variant)}</div>' for variant in family.variants
        )
        rows.append(
            f'<tr><td class="number">{len(family.sections)}</td>'
            f"<td>{escape(family.main)}{variants}</td></tr>"
        )
    return (
        "<h2>Phrase families</h2><table><tr><th>sections</th><th>phrase</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _pairs(report: ScanReport, top: int) -> str:
    rows = [
        f"<tr><td>{escape(report.section_ids[pair.first])} / "
        f"{escape(report.section_ids[pair.second])}</td>"
        f'<td class="number">{pair.plain_similarity:.2f}</td>'
        f'<td class="number">{pair.content_similarity:.2f}</td></tr>'
        for pair in report.confusable_pairs[:top]
    ]
    return (
        "<h2>Confusable pairs</h2><p>Sections that look alike mainly because of boilerplate.</p>"
        "<table><tr><th>sections</th><th>similarity with</th><th>without</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _sections_table(report: ScanReport, top: int, redact: bool) -> str:
    header = "<tr><th>id</th><th>share</th>" + ("" if redact else "<th>content text</th>")
    rows = []
    for section in report.sections[:top]:
        content = "" if redact else f"<td>{escape(section.hard_text[:200])}</td>"
        rows.append(
            f"<tr><td>{escape(section.id)}</td>"
            f'<td class="number">{section.boilerplate_share:.0%}</td>{content}</tr>'
        )
    return f"<h2>Sections by boilerplate share</h2><table>{header}</tr>{''.join(rows)}</table>"


def _side_by_side(report: ScanReport, masks: Sequence[Mask]) -> str:
    positions = list(range(len(masks)))
    note = ""
    if len(positions) > SIDE_BY_SIDE_LIMIT:
        positions = sorted(random.Random(0).sample(positions, SIDE_BY_SIDE_SAMPLE))
        note = f"<p>Showing a sample of {SIDE_BY_SIDE_SAMPLE} of {len(masks):,} sections.</p>"
    legend = (
        '<p class="legend"><span class="boilerplate">boilerplate</span>'
        '<span class="protected">protected</span><span class="atomic">atomic</span></p>'
    )
    blocks = [
        f'<div class="section"><header>{escape(report.section_ids[position])} · '
        f"{masks[position].boilerplate_share:.0%} boilerplate</header>"
        f"{highlight(masks[position])}</div>"
        for position in positions
    ]
    return "<h2>Sections</h2>" + legend + note + "".join(blocks)


def highlight(mask: Mask) -> str:
    """The original text as HTML, with boilerplate, protected and atomic text marked."""
    classes = [""] * len(mask.original)
    for start, end in mask.atomic_spans:
        classes[start:end] = ["atomic"] * (end - start)
    previous_end: int | None = None
    for (start, end), flag in zip(mask.spans, mask.flags, strict=True):
        if flag:
            run_start = start if previous_end is None else min(start, previous_end)
            classes[run_start:end] = ["boilerplate"] * (end - run_start)
        previous_end = end if flag else None
    for start, end in mask.protected_spans:
        classes[start:end] = ["protected"] * (end - start)

    pieces: list[str] = []
    run_start = 0
    for position in range(1, len(classes) + 1):
        if position == len(classes) or classes[position] != classes[run_start]:
            text = escape(mask.original[run_start:position])
            css = classes[run_start]
            pieces.append(f'<span class="{css}">{text}</span>' if css else text)
            run_start = position
    return "".join(pieces).replace("\n", "<br>")
