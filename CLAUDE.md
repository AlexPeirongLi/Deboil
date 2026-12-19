# deboil — instructions for Claude Code

## What this project is
deboil is an Apache-2.0 Python library and CLI. It finds wording that repeats across many sections of one document collection (boilerplate: legal clauses, contract templates, standard notes) and stops it from confusing RAG search and clustering. The LLM always gets the original text; deboil only changes scoring and grouping.

The full design is in `docs/DESIGN.md`. Read it before any work. When the design and this file disagree, this file wins; when you change a design decision, update `docs/DESIGN.md` in the same commit.

## Working prototype
`prototype/` holds the throw-away prototype that validated the design. Reuse its logic, not its structure.
- `prototype/deboil_proto/deboil.py`: Deboil.fit/transform/save/load, Mask, SoftBM25 (about 230 lines).
- `prototype/deboil_proto/check.py`: expected results. Run `cd prototype/deboil_proto && python check.py`.
- `prototype/deboil_proto/cli.py`: `search --compare` demo (typer + rich).
- `prototype/deboil_proto/phrases_two_stage.py`: phrase families for the scan report (the chosen two-stage method).
- `prototype/partial_share_test.py` (Chinese toy set) and `prototype/pt_test.py` (Portuguese toy set): golden test data.
- `prototype/rulepacks/*.yaml`: first two rule packs (zh-standards, pt-law).

Golden numbers that the real code must reproduce with default settings:
| Toy set | Plain BM25 top-1 / mean rank | Soft (default, weight 0.2) | Soft + content-only length |
| --- | --- | --- | --- |
| Chinese (partial_share_test) | 2/8 / 1.75 | 2/8 / 1.75 | 8/8 / 1.00 |
| Portuguese (pt_test) | 0/8 / 5.62 | 0/8 / 5.00 | 4/8 / 3.75 |

## Decisions that must not change without asking Alex
- Soft mode is the default for search: boilerplate tokens weight 0.2, normal section length (all tokens; content-only length is the `length="content"` option), IDF from the full text, Lucene BM25 form (no (k1+1) factor). Hard mode (removal) is an option for clustering and trees; embeddings for search use the original text (hard text cut dense recall@8 by 40%, see docs/DESIGN.md).
- Queries are never masked. Hard text never goes to the LLM.
- Detector: character 6-grams, counted once per section; min_share "auto" = most common count in the document-frequency histogram above floor max(3, 1% of sections), used only if it is a clear template peak (`min_prominence`, default 2.0); otherwise nothing is boilerplate. Optional cap `max_flagged_share` (default None). deboil targets heavily templated collections, not general legislation. `Deboil.for_templates()` / `--templates` is the opt-in for known template collections (no gate, no cap); it helps pick the right document, not the passage.
- Search scores whole documents too when each section's source document is known: section / best section + `document_weight` (default 2) × document / best document. Opt-in (`documents=`); in the CLI on by default only with `--templates`. It hurts when answers span documents (STARD). With `--templates` the CLI uses `section_weight=1.0`: the template steers the document choice only. Document names count only for question words that occur in no section and in exactly one name (`match_document_names`).
- Masking: a word is boilerplate only if >= 80% of its characters are covered. Chinese: masking per character, scoring tokens = overlapping character bigrams.
- Rule packs match on case-preserved NFKC text; detection uses lowercased text; both share one offset map.
- Two protection levels: `protect` (never hidden: codes, article references) and `atomic` (amounts, dates: hidden only as a whole unit). Amounts must never be in `protect`.
- Only 4 core dependencies: numpy, regex, pyyaml, typer. Everything else is an extra.
- Never commit dataset text. Loaders download from the original source.
- Never use any data, code or documents from Alex's employer. Public data and self-written examples only.

## Build order (see docs/DESIGN.md, "Build plan")
1. Week 1: repo skeleton (src layout, pyproject with hatchling + hatch-vcs, CI), then model, normalise, tokenize, detect, protect + rule packs, mask, phrases, with unit, property (hypothesis) and golden tests.
2. Week 2: score/bm25 with the reference test against bm25s (Lucene form), eval harness, STARD and LegalBench-RAG-mini loaders, first results for the 3 Jan go/no-go gate.
3. Later weeks: CLI, reports, adapters, docs, as in the design.

## Commands
- Install: `pip install -e ".[dev]"`
- Tests: `pytest` (the 10,000-section speed gate is marked `speed`; CI runs it without coverage)
- Coverage: `pytest -m "not speed" --cov`
- Lint and types: `ruff check . && ruff format --check . && mypy`

## How to work
- Small commits, each with tests. Run the full test suite before every commit.
- Python 3.11+, ruff, mypy --strict on the core package.
- Clear, full-word names. Keep the code simple enough that Alex can explain every part.
- Alex reviews every change. After each step, give him a short summary: what changed, why, and what to check.
- Alex writes all public posts (Hacker News, Reddit) himself. You may draft README and docs text.
