# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/);
0.x releases may change the API.

## Unreleased

### Added

- `deboil check PATH --examples questions.jsonl` and `choose_mode()`: run plain
  search and template mode on example questions with known answers and recommend
  one. Template mode is chosen only if its mean gain is more than one standard
  error above zero. Warns below 50 examples.
- `deboil check PATH --questions questions.txt` and `guess_mode()`: a rougher
  guess from questions without answers. Suggests template mode when at least half
  the questions contain a word found in at most two documents and in at least
  two sections of one of them.

### Changed

- Search can score whole documents: pass `documents=` (the source of each section)
  to `SoftBM25.index()`, and each section's score becomes its share of the best
  section score plus `document_weight` (default 2) times its document's share of
  the best document score. Opt-in: for collections where each answer sits in
  one document (STARD, with answers across several laws, got worse). On by default
  with `deboil search --templates` (`--document-weight`);
  `document_key=` on the LangChain retriever, `score_documents=True` on the
  LlamaIndex one. ContractNLI right document at rank 1: 0.320 plain, 0.646 with
  templates, 0.774 with templates and document scores.
- `section_weight` on `SoftBM25` and both retrievers: the boilerplate weight for
  section scores alone. `deboil search --templates` uses 1.0, so the template only
  steers the choice of document (ContractNLI top-8 recall 0.448 → 0.503, CUAD
  0.068 → 0.096, right document 0.774 → 0.762).
- Document names as a fallback (`match_document_names`, on with document scores):
  a question word that occurs in no section and in exactly one document name
  points to that document. ContractNLI right document 0.762 → 0.914; never fires
  on CUAD or MAUD.
- The automatic threshold is used only when the collection has a clear copied
  template (`min_prominence`, `--min-prominence`); otherwise nothing is hidden.
- `Deboil.for_templates()` and `--templates` for collections built from one
  template: helps pick the right document (ContractNLI NDAs: 0.320 → 0.646).
- Optional cap on the share of flagged tokens (`max_flagged_share`,
  `--max-flagged-share`, off by default).
- Soft BM25 counts every token towards section length by default (`length="plain"`).
  Content-only length is still available as `length="content"`, also on both
  retriever adapters.

### Added

- Boilerplate detection with character 6-grams and an automatic threshold.
- Rule packs with protect, atomic, split, allow and tests; built-in `generic`,
  `zh-standards`, `zh-law`, `pt-law`, `eu-law`, `en-contracts` and `finance`.
- Masks, hard text and soft BM25 (Lucene form, sparse score storage).
- Phrase families, confusable pairs, similarity matrix and reciprocal rank fusion.
- Command-line tool: `scan` (terminal, JSON, HTML), `clean`, `fit`, `search`,
  `allow`, `packs`.
- LangChain and LlamaIndex adapters.
- Optional Chinese word segmentation with rjieba (`chinese_tokens="words"`, `deboil[cjk]`).
- `--count-by document` and `Deboil.fit(sections, documents)` to count shared wording
  once per document instead of once per section.
- A warning when a saved model is used on a collection that is more than 20% new.
- `examples/leases`: a self-written rental agreement collection for the demo.
- `deboil.eval`: recall, MRR and nDCG, a paired randomisation test with bootstrap
  intervals, `compare()` for two engines, STARD and LegalBench-RAG-mini loaders,
  character recall; `benchmarks/stard.py` and `benchmarks/legalbench_rag.py`.
