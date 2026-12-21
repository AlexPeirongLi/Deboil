# Command line

| Command | What it does |
| --- | --- |
| `deboil scan PATH` | Report in the terminal, as JSON or as one HTML file |
| `deboil clean PATH --out OUT` | Writes hard text as JSONL (id, text, hard_text, share, spans) or one .txt per section |
| `deboil fit PATH --model m.deboil` | Saves the model; the other commands accept `--model` and warn once more than 20% of the sections are new |
| `deboil search PATH "question" --compare` | Plain BM25 and deboil side by side |
| `deboil check PATH --examples q.jsonl` | Tries plain search and `--templates` on your example questions and says which to use |
| `deboil allow "phrase" --pack my.yaml` | Adds a phrase that must never be hidden |
| `deboil packs` | Lists the built-in rule packs |

## Input

- a folder of `.txt` or `.md` files (one section per file unless you split);
- a `.jsonl` file, text in `text` or `--text-field NAME`, id in `id`;
- a `.csv` file, text in `text` or `--column NAME`, id in `id`.

Files are read as UTF-8; a byte-order mark is ignored. Convert PDF and Word
files first, for example with docling, pymupdf or markitdown.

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

## Choosing a mode with `check`

`deboil check PATH --examples questions.jsonl [-k 10]` runs every example
question with plain search and with `--templates`, and counts how many of the
known answers each puts in the top k. Each line of the file is one example:

```json
{"question": "Does the NDA with Acme let them keep copies?", "relevant": ["acme-nda.txt"]}
```

`relevant` lists section ids (`file.txt#3` after splitting) or file names; a
file name counts as found when any of its sections is in the top k. Label at the
level you care about: if you need the right passage, list sections. Template
mode often finds the right file while ranking the passages inside it worse, so
file labels can recommend it where passages lose (on BSARD statutes, deciding on
files cost 0.8 points of recall@100; deciding on passages, 0.4). Template
mode is recommended only if its average gain is more than one standard error
above zero. Use 50 or more examples: with fewer,
the choice can go either way when the two modes are close.

Without answers, `deboil check PATH --questions questions.txt` (one question
per line) gives a rougher guess: it counts the questions that contain a word
found in at most two of your files and in at least two sections of one of them,
such as a party name, that is, questions that say which document they mean. A
rare word found in one section only points to a passage and does not count. If
at least half the questions name a document, it suggests `--templates`. In
Chinese, character pairs count as words. This matched the measured outcome on
twelve question sets from ten collections; legal and news collections where
template mode does not help stayed at or below 16%, but Chinese statutes reached
32% and Wikipedia 48%. It is still a guess: use 50 or more questions, and confirm with `--examples` when you can.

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
