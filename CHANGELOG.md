# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/);
0.x releases may change the API.

## 0.1.0 (unreleased)

First release.

### Search

- Boilerplate detection with character 6-grams. The automatic threshold is used
  only when the collection shows a clear copied template (`min_prominence`);
  otherwise nothing is hidden and search is plain BM25.
- `Deboil.for_templates()` and `--templates` for collections known to share a
  template.
- Soft BM25: boilerplate tokens count 0.2 (Lucene form, sparse score storage);
  `length="content"` and an optional flagged-share cap (`max_flagged_share`).
- Document scores (`SoftBM25.index(..., documents=)`): each section's score is its
  share of the best section score plus `document_weight` (default 2) times its
  document's share of the best document score. `section_weight` sets the
  boilerplate weight for section scores alone, and `match_document_names` uses a
  document name for question words that occur in no section and in exactly one
  name. Opt-in; `deboil search --templates` turns them on. On fresh ContractNLI
  questions the right document came first for 0.762 of questions with text alone
  (0.914 with names) against 0.320 with plain BM25, and top-8 character recall
  rose from 0.088 to 0.503 (0.603). They hurt when answers span documents (STARD).

### Tools

- Rule packs with protect, atomic, split, allow and tests; built-in `generic`,
  `zh-standards`, `zh-law`, `pt-law`, `eu-law`, `en-contracts` and `finance`.
- Masks and hard text for clustering and embeddings; phrase families, confusable
  pairs, similarity matrix and reciprocal rank fusion.
- Command-line tool: `scan` (terminal, JSON, HTML), `clean`, `fit`, `search`,
  `allow`, `packs`.
- LangChain and LlamaIndex adapters.
- Optional Chinese word segmentation with rjieba (`chinese_tokens="words"`, `deboil[cjk]`).
- `--count-by document` and `Deboil.fit(sections, documents)`.
- A warning when a saved model is used on a collection that is more than 20% new.
- `examples/leases`: a self-written rental agreement collection for the demo.
- `deboil.eval`: recall, MRR and nDCG, a paired randomisation test with bootstrap
  intervals, `compare()`, STARD and LegalBench-RAG loaders, character recall.
