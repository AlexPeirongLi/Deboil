# Command line

| Command | What it does |
| --- | --- |
| `deboil scan PATH` | Report in the terminal, as JSON or as one HTML file |
| `deboil clean PATH --out OUT` | Writes hard text as JSONL (id, text, hard_text, share, spans) or one .txt per section |
| `deboil fit PATH --model m.deboil` | Saves the model; the other commands accept `--model` and warn once more than 20% of the sections are new |
| `deboil search PATH "question" --compare` | Plain BM25 and deboil side by side |
| `deboil diff PATH --templates` | What each file adds to the shared template, and which template phrases it lacks |
| `deboil keys PATH` | The phrases that tell each file apart, for chunk headers before embedding |
| `deboil allow "phrase" --pack my.yaml` | Adds a phrase that must never be hidden |
| `deboil packs` | Lists the built-in rule packs |

## Input

- a folder of `.txt`, `.md`, `.pdf` or `.docx` files (one section per file unless
  you split); PDF needs `pip install "deboil[pdf]"`, Word `"deboil[docx]"`;
- a `.jsonl` file, text in `text` or `--text-field NAME`, id in `id`;
- a `.csv` file, text in `text` or `--column NAME`, id in `id`.

Text files are read as UTF-8; a byte-order mark is ignored. PDF pages are joined
with blank lines, and Word headings become Markdown headings, so `--split heading`
follows the document's structure. Scanned PDFs need OCR first; for complex layouts
(tables, columns) a converter such as docling or markitdown gives better text.

## Splitting

`--split none | paragraph | heading | article | regex:PATTERN`

`article` uses the `split` patterns of the loaded rule packs (第X条, Artigo X.º).
`heading` splits at Markdown headings.

`--count-by section | document` (default `section`): with `document`, a run of
wording counts once per input document instead of once per section, so a phrase
that one long document repeats in every article is not treated as boilerplate.
The automatic threshold is then chosen from document counts.

`--document-weight VALUE` (search only; default `2` with `--templates`, otherwise
`0`): sections are ranked by
their own score plus VALUE times the score of their whole input document, both
relative to the best match, so the sections of the best-matching document come
first. `0` ranks sections on their own. Use it when each answer sits in one file;
when answers span several files it hurts. With `--templates`, the template is
turned down only for the file scores; sections are ranked on their full wording.
A question word that appears in no section but in exactly one file name also
points to that file. With `--compare` both columns use it.

`--templates`: the documents share a template (NDAs, leases, forms), so the most
common repeat is always treated as boilerplate. This helps pick the right
document among look-alikes; it does not help find the passage.

`--min-prominence VALUE | off` (default `2`): with automatic detection, how
sharply the copied template must stand out in the histogram; below that,
nothing is hidden. `--max-flagged-share SHARE | off` (default `off`): raise the
threshold until at most SHARE of tokens are flagged.

## Diff and keys options

- `deboil diff`: `--document FILE` (repeat for several) shows only those files;
  `--common-share SHARE` (default 0.5): a template phrase counts as missing from a
  file when at least SHARE of the files contain it; `--format terminal | json`.
  Without `--templates` most collections show no template, and every passage
  counts as added.
- `deboil keys`: `--count N` (default 8) phrases per file; `--format terminal | json`.

See [Look-alike documents](look-alike-documents.md).

## Scan options

- `--format terminal | json | html` (`html` needs `--out`)
- `--fail-above SHARE`: exit with code 3 if the mean boilerplate share is above
  SHARE, for use in CI
- `--redact`: show only phrases and counts, no section text
- `--protect PACK`: repeat for several packs; built-in names or .yaml files

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | OK |
| 1 | Error (unreadable input, bad rule pack, ...) |
| 2 | Wrong usage |
| 3 | `--fail-above` limit passed |
