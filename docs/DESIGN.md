# deboil — refined idea and design

Dec 18, 2026 · @Alex

## Summary

Build **deboil**: a free Python library and command-line tool (Apache-2.0) that finds wording repeated across many sections of one document collection and stops it from confusing RAG search and clustering. The LLM always gets the original text. Launch: Monday 1 Feb 2027, 00:00 UTC.

- **Problem:** repeated legal or template wording makes unrelated sections look similar, and it makes clauses long, so BM25 gives them a lower score.
- **Fix:** soft mode for search (boilerplate words count 0.2; content-only section length is an option, not the default); hard mode (boilerplate removed) is an option for clustering and trees. Embeddings for search use the original text: hard text cut dense recall@8 by 40% on LegalBench-RAG-mini (see "General boilerplate" under Evidence so far).
- **Evidence so far (toy data only):** correct clause first in 8/8 instead of 2/8 (Chinese) and 4/8 instead of 0/8 (Portuguese). A 230-line prototype of the API works and found 3 design bugs, now fixed.
- **Gap:** no RAG library has this feature. The closest published method (SAC) needs an LLM call for each document.
- **Decision point:** go/no-go on 3 Jan 2027, on STARD and LegalBench-RAG-mini, with significance tests.

## The idea

The tool is general and works in any language. Chinese standards are only the first example; contracts, rental agreements, EU law, policies and financial reports have the same problem.

1. **What:** deboil, an Apache-2.0 Python library and CLI for document collections with heavy repeated wording (boilerplate).
2. **Problem:** shared wording makes unrelated sections look similar, so clusters and RAG trees group by template, not by topic. It also makes clauses long, so BM25 under-scores them.
3. **Two modes:** hard (remove boilerplate words, for clustering, trees, embeddings and similarity) and soft (the default for search: boilerplate weight 0.2 with normal length; the length fix is an option). The LLM always reads the original text.
4. **Main insight:** most of the search gain comes from the length fix, not from deleting words. Questions about the boilerplate itself (for example “what is the fine”) still work in soft mode.
5. **Safety:** rule packs protect identifiers (standard codes, article numbers); amounts and dates are hidden only as whole units; only whole words are hidden; the threshold is set from the data; a scan report and an allow list show and control what is hidden.
6. **Gap:** no RAG framework has a boilerplate option. deboil runs locally, costs nothing, gives the same result every time, and can work together with SAC.
7. **Evidence:** toy data only so far (section 3).
8. **Real tests:** LegalBench-RAG-mini, STARD, JurisTCU, MultiEURLEX, FinanceBench sample, SciFact, against strong baselines including SAC.
9. **Honest risks:** real gains may be small; the effect on dense search is unknown; the filter can hide too much.
10. **Path:** 6 weeks of building, launch 1 Feb 2027. Claude writes the code; Alex reviews it, decides go/no-go, and writes all public posts himself.

## Evidence so far

Soft mode put the correct clause first in 8 of 8 Chinese questions and 4 of 8 Portuguese questions, against 2 and 0 for plain BM25. All data was written by us, so this shows the method can work, not that it works on real collections.

**Toy search tests** (40 sections each, 8 questions, automatic threshold = 8 sections):

| Method | Chinese: top-1 / mean rank | Portuguese: top-1 / mean rank |
| --- | --- | --- |
| Plain BM25 | 2/8 / 1.75 | 0/8 / 5.62 |
| Down-weight only (0.5, no length fix) | 2/8 / 1.75 | 0/8 / 5.00 |
| Length fix only | 8/8 / 1.00 | 4/8 / 7.25 |
| Soft: weight 0.2 + length fix (`length="content"`) | 8/8 / 1.00 | 4/8 / 3.75 |
| **Soft: weight 0.2, normal length (default since 19 Dec)** | **2/8 / 1.75** | **0/8 / 5.00** |
| Hard: remove + length fix | 8/8 / 1.00 | 4/8 / 3.00 |

The length fix gave the toy gain but hurt on real data: on LegalBench-RAG-mini, weight 0.2 with content-only length lowered recall@8 by 24% (p = 0.003) and it cut JurisTCU nDCG@10 by 0.059 (p < 0.0001), while weight 0.2 with normal length raised it and lifted right-document@1 from 0.77 to 0.87. Normal length became the default on 19 Dec 2026 (Alex's decision); `length="content"` stays available.

**Other results:**

| Test | Result |
| --- | --- |
| Similarity between 4 unrelated penalty clauses | 0.593 before, 0.063 after (section-to-section similarity, not search) |
| Clustering toy | nearest neighbour changed from “same template” to “same topic” |
| Hard masking for search (Portuguese) | worse when the question asks about the boilerplate (“qual a coima”) → reason for soft mode |
| n-gram length (Chinese) | n = 3 changed 10/32 normal rules, n = 4 3/32, n = 5 to 8 0/32 → n = 6 |
| Speed (pure Python) | 10,000 sections, 4.2 million characters: about 3 s |
| Own BM25 vs bm25s (Lucene form) | identical rankings; scores equal after removing the (k1+1) factor |
| Rule packs | the example check found 2 real pattern bugs in the first Portuguese pack |

**Prototype** (about 230 lines, follows the planned API): same numbers as above; save and load give identical masks; the model file is byte-identical for the same input. It found 3 design bugs, all fixed: rule packs ran on lowercased text (“GB 50010-2010” was not protected); amounts under `protect` stopped the Portuguese gain (4/8 → 0/8), so amounts must be `atomic`; the hard text left punctuation behind.

**General boilerplate (19 Dec 2026, pre-registered).** Seven ways to help collections without a shared template all failed, three of them with significant harm: page headers and footers (BM25 and embeddings, MMLongBench-Doc and FinanceBench PDFs), spans of 8+ words repeated in at least 1% of documents (STARD, JurisTCU, LegalBench-RAG, FinanceBench), dropping near-duplicate results, embeddings without repeated spans, EU-law clustering without repeated spans (worse in 22 of 23 languages) and a query-time variant that treats what the top 100 results share as boilerplate. Text repeated almost everywhere already gets almost no BM25 weight from IDF; text repeated within a group (running titles, a company's reused 10-K wording, a base regulation) marks the group, so removing it hurts. Embedding hard text cut dense recall@8 on LegalBench-RAG-mini from 0.164 to 0.098 (templates preset, bge-small); deboil BM25 plus embeddings of the original text was the best hybrid (right document first 0.813 → 0.870).

**Limits:** self-written data; one question style; 40 sections per set; settings chosen by us; no dense-retrieval test (Hugging Face is blocked in this workspace). The real proof needs STARD, LegalBench-RAG-mini and JurisTCU.

## Competitors and related work

No library found in Dec 2026 hides repeated wording inside a collection to improve RAG scoring. The closest work, SAC, confirms the problem but uses an LLM to fix it.

| Tool or paper | What it does | Difference from deboil |
| --- | --- | --- |
| [Summary-Augmented Chunking (SAC), NLLP 2025](https://aclanthology.org/2025.nllp-1.3) | Names the failure “Document-Level Retrieval Mismatch” (chunks from the wrong, similar legal document); adds an LLM summary of the document to each chunk; tested on LegalBench-RAG | Needs an LLM call for each document; research code, not a library. Use as a baseline and test SAC + deboil together |
| [Chunk filtering, arXiv 2604.24334 (Apr 2026)](https://arxiv.org/abs/2604.24334) | Drops whole redundant chunks (semantic, topic, named-entity filters) to make the index smaller | Deletes chunks to save storage; deboil keeps every chunk and only changes scoring |
| [ChunkRAG](https://arxiv.org/abs/2410.19572) | An LLM filters chunks after retrieval | Works after the search, so it cannot find a clause the search missed |
| Web boilerplate tools (trafilatura type, Apify cleaners) | Remove menus, footers and ads from HTML | A different problem: deboil works on repeated wording inside the real text |
| LangChain, LlamaIndex, Haystack, Dify, RAGFlow | RAG frameworks | No boilerplate option; deboil plugs into them through adapters |

Supporting finding: templates hurt BM25 more than dense retrieval (arXiv 2611.20455).

## Design

deboil uses a fit/transform pattern, like scikit-learn: `fit` learns the boilerplate from the whole collection once; `transform` applies it to any section, including new ones. One shared Mask object feeds every output, so search, hard text and the report always agree.

```
Read + split ──► Normalise ──────► Detect ───────────► Protect
(files →         (NFKC + offset    (shared 6-char       (YAML rule packs)
 sections)        map)              runs)                    │
                                      │                      ▼
                                      ▼                    MASK  (flag per token)
                                  Model file ────────────►   │
                                  (save / load)              │
              ┌──────────────────┬──────────────────┬────────┴─────────┐
              ▼                  ▼                  ▼                  ▼
          Soft BM25          Hard text          Similarity        Scan report
          (search, w 0.2)    (embeddings,       (pairwise         (terminal, JSON,
              │               trees)             matrix)           HTML)
              └──────┬───────────┘
                     ▼
          Adapters: LangChain, LlamaIndex, RAPTOR
```

Detection and the model file happen once at fit time; the Mask is rebuilt for each section and is the single source for search, hard text, similarity and the report.

### Public Python API

```python
from deboil import Deboil, SoftBM25
db = Deboil().fit(texts)
hits = SoftBM25(db).index(texts).search("query", k=8)
```

| Name | What it does | Returns |
| --- | --- | --- |
| `Deboil(config=None, **overrides)` | Creates the tool with its settings | – |
| `.fit(sections, documents=None)` / `.transform(sections)` / `.fit_transform(sections, documents=None)` | Learns the boilerplate (optional document id per section to count per document) / builds a Mask per section | itself / list of Mask |
| `.scan()` | Builds the scan report | ScanReport |
| `.save(path)` / `Deboil.load(path)` | Saves or loads the model (JSON, `schema_version`) | – |
| `SoftBM25(db, weight=0.2, k1=1.5, b=0.75, length="plain")` `.index()` `.search(q, k)` | Soft search | list of Hit (position, id, score) |
| `hard_text(db, sections)` | Text without boilerplate, for embeddings | list of str |
| `similarity_matrix(db, sections, method=...)` | Pairwise similarity (TF-IDF or your embedder) | numpy array |

- **Mask** (frozen dataclass): original text, scoring tokens, a boilerplate flag per token, character spans in the original, protected spans, boilerplate share. Questions are tokenized but never masked.
- **Defaults:** n = 6, min\_share = “auto”, min\_sections = 20 (warning; error below 5), weight = 0.2, length = "plain", cover\_threshold = 0.8, protect = \[“generic”\], allow = \[\].
- **Errors:** DeboilError, NotFittedError, TooFewSectionsError, ModelVersionError, RulePackError.
- **Promises:** the same input gives the same output; only names in `deboil.__all__` are public; 0.x may change with a changelog note; 1.0 after the real benchmarks.

### Text handling

- **Normaliser:** NFKC plus lowercase for detection, with a map back to the original characters. Rule packs match on the case-preserved text (prototype bug 1). NFKC runs per grapheme cluster, so “e” + combining accent and the precomposed “é” give the same runs; lowercasing that would change a character’s length (“İ”) is skipped, so the cased and lowercased text share one offset map.
- **Tokens:** spaced languages use words; Chinese masks per character and scores with overlapping character pairs (like Lucene’s CJK analyzer). A pair is boilerplate only if both characters are covered. A Han character with no Han neighbour is kept as a one-character token, as Lucene does; the prototype dropped it. The golden numbers are unchanged. rjieba words are an option: `Deboil(chinese_tokens="words")` with `deboil[cjk]`. Segmented words of three or more characters follow the 80% word rule; on the Chinese toy set, words give plain BM25 4/8 top-1 (bigrams 2/8) and the same 8/8 in soft mode. On STARD, words were worse than bigrams for plain BM25 (dev R@100 0.626 against 0.651), so bigrams stay the default and words are opt-in.
- **Word rule:** a word is hidden only if 80% or more of its characters are boilerplate, so words are never cut into pieces.

### Detector

1. Collect every 6-character run of each section as a hash.
2. Count the sections that contain each run, once per section.
3. Threshold “auto” = the most common count in the histogram, at or above a floor of max(3, ⌈1% of sections⌉); ties go to the smaller count. If no run reaches the floor, nothing is boilerplate. The model keeps the reason for the threshold for the report. It was correct on both toy sets. With several boilerplate families it can find only the largest one, which hides too little (the safe error).
4. Template gate (`min_prominence`, default 2.0; `None` turns it off). The most common count is used only if it is a real template peak: above the floor, shared by at least 20 runs, and at least 2 times the largest histogram bin between 0.5 and 1.5 times that count (leaving out 2 counts on either side, where small template variants land). Otherwise nothing is boilerplate, fit warns, and search equals plain BM25. Why: copied templates give a sharp peak, while real legislation repeats in a smooth spread, where the mode lands at or near the floor and flags 64–94% of tokens, which hurt JurisTCU search (nDCG@10 −0.019 to −0.033, p < 0.001) and MultiEURLEX clustering (ARI 0.074 → −0.020). Measured prominence: Chinese toy ∞, Portuguese toy 3.0, lease demo 7.0; LegalBench-RAG all 1.1, MAUD 1.04, CUAD / PrivacyQA / ContractNLI mode at the floor, STARD 3 runs in the mode bin. **Positioning (19 Dec 2026, Alex): deboil targets heavily templated collections, not general legislation.** On the public legal benchmarks no threshold gave a consistent search gain; the pre-registered reading there is no-go plus a Pivot A fail. The gate keeps deboil neutral on such data; template-heavy benchmarks are being chosen and tested next. The one robust real-data gain (LegalBench-RAG right document at rank 1, 0.771 → 0.831) came from the ungated detector; with the gate it is gone.
**Template collections (19 Dec 2026, benchmark thread, pre-registered, fresh questions, each collection indexed on its own).** The gate found no peak on any of the four real template collections (ContractNLI, MAUD, CUAD, ACORD), so the default equals plain BM25 there. ContractNLI, right document at rank 1, 500 questions over 95 NDAs: plain 0.320, ungated weight 0.2 0.646 (p < 0.0001), capped at 25% 0.390, gated 0.320. MAUD and CUAD are at ceiling (0.98–1.0) under every system; ACORD nDCG@10 0.109 plain against 0.097 ungated (p = 0.28); chunk recall@8 does not move anywhere. Decision: the gate stays the safe default, and `Deboil.for_templates()` (`--templates`: no gate, no cap, weight 0.2, normal length) is the explicit opt-in for collections the user knows share a template. Its one claim: it helps pick the right document when many documents share a template; it does not help find the passage. The gate itself never fired on real data, only on the toy sets and the self-written leases.
5. Optional flagged-share cap (`max_flagged_share`, default `None`): raises the threshold until at most that share of tokens is flagged, measured on a fixed sample of up to 2,000 sections. Flagging up to about 25% was neutral on STARD, LegalBench-RAG and JurisTCU.
4. Mark the characters that boilerplate runs cover.

Time grows in direct proportion to the text size: about 3 s for 10,000 sections in pure Python. Below 200 sections the report warns that the automatic threshold is not reliable. A “topic guard” is research for 0.5.

### Rule packs

YAML files with `protect` (never hidden: standard codes, article and law references), `atomic` (hidden only as a whole unit: amounts, dates, durations), `split` (where a section starts), `allow` (phrases never hidden) and `tests`. Every pattern must compile, must not match the empty string, and every example must match in full when the pack loads, else RulePackError; unknown keys are errors too, to catch typos. `tests.should_match` strings must be found by a `protect` or `atomic` rule; `tests.should_not_match` strings must not be found by any `protect` rule. Patterns, examples and tests are NFKC-normalised on load, because rules run on NFKC text: NFKC turns “º” into “o”, so the prototype’s pt-law patterns (`n.º`, `12.º`) never matched (prototype bug 3). Load order: generic → built-in packs → your files. The `generic` pack is language-neutral: it protects § references and international standard codes (ISO, IEC, EN, IEEE, ASTM, DIN, BS) and makes dates, percentages and amounts with a currency symbol or code atomic. Built-in for 0.2: generic, zh-standards, zh-law, pt-law, eu-law, en-contracts, finance. The checker warns when a `protect` pattern looks like an amount (prototype bug 2).

### Soft BM25

- Term count = normal occurrences + 0.2 × boilerplate occurrences.
- Section length = all tokens by default (`length="plain"`). Non-boilerplate tokens only (the length fix, `length="content"`) won on the toy sets but lost on LegalBench-RAG-mini, so it is an option.
- IDF from the full text. Content-only IDF made boilerplate words look rare and was worse (Portuguese mean rank 6.12 against 3.75).
- Lucene form without the (k1+1) factor, so scores match bm25s and Elasticsearch.
- Own numpy code with precalculated scores, because bm25s has no option for per-word weights or custom lengths.
- Document scores: when the index knows each section's source document, whole documents are scored with the same formula (term counts and lengths summed over the document, IDF over documents). A section's score is section / best section + `document_weight` (default 2) × document / best document. This was the largest gain for picking the right document among look-alikes (ContractNLI, 500 fresh questions: right document at rank 1 0.320 plain, 0.646 templates, 0.680 plain + document scores, 0.774 templates + document scores; top-8 character recall 0.088 → 0.448). It also raised top-8 recall on CUAD (0.043 → 0.094 plain) and MAUD (0.003 → 0.022 plain). Weights 0.5–2 were tried on the other questions; 2 kept the best recall. About 20% of ContractNLI questions name parties that appear only in the file name, so text alone cannot reach 1.0. It is opt-in because it hurts when answers span documents: STARD with articles grouped into their 1,258 laws, R@100 0.651 → 0.587 (p = 0.001), R@10 0.420 → 0.333. The CLI turns it on only with `--templates`; the adapters only when asked. Matching words unique to one file name added 4 points on ContractNLI but cost 6 on CUAD, so file names are not used. With document scores the boilerplate weight can differ between the two levels (`section_weight`): 0.2 for documents and 1.0 for sections kept the right document within noise (0.774 → 0.762) and raised top-8 recall on ContractNLI (0.448 → 0.503), CUAD (0.068 → 0.096) and MAUD (0.002 → 0.022), so `--templates` uses it.
- Document names as a fallback: a question word that occurs in no section and in exactly one document name (split at separators and CamelCase, extension dropped) adds 1 to that document's relative score. Using all name words cost CUAD 6 points, because company names in file names also occur in the text; restricting to words absent from the text kept CUAD and MAUD unchanged (never fired) and took ContractNLI fresh questions from 0.762 to 0.914 (top-8 recall 0.503 → 0.603). The bonus of 1 was chosen on the other ContractNLI questions (0.5: 0.807, 1: 0.893, 2: 0.904).
- Hybrid search: Reciprocal Rank Fusion, 1/(60 + rank). The index is linked to the model hash.

### Command-line tool

| Command | What it does |
| --- | --- |
| `deboil scan PATH` | Report in terminal, JSON or HTML; `--fail-above SHARE` for CI |
| `deboil clean PATH --out OUT` | Writes hard text or JSONL (id, text, hard\_text, share, spans) |
| `deboil fit PATH --model m.deboil` | Saves the model; other commands take `--model` |
| `deboil search PATH "question" --compare` | Plain BM25 and deboil side by side (the demo) |
| `deboil bench DATASET` | Runs the benchmarks (`deboil[eval]`) |
| `deboil allow "phrase" --pack my.yaml` | Adds a phrase to your allow list |
| `deboil packs` | Lists the built-in rule packs |

- Input: a folder of .txt or .md, .jsonl (`--text-field`), .csv (`--column`); read as UTF-8 with BOM handling. PDF and Word: convert first (docling, pymupdf, markitdown).
- `--split none | paragraph | heading | article | regex:PATTERN`; “article” uses the rule-pack split patterns (第X条, Artigo X.º, Section X, Article X). Warning below 20 sections.
- `--count-by section | document`: count each run once per section (default) or once per input document.
- Exit codes: 0 OK, 1 error, 2 wrong usage, 3 `--fail-above` limit passed.
- Search preview shows the **content text** by default, with a marker such as “\[+62% boilerplate\]”. The prototype showed that the original text makes all penalty hits look identical.

### Adapters

One embedding wrapper serves every framework (documents embedded as hard text, questions unchanged). It is kept for experiments only: for search, embed the original text and let deboil change the BM25 side.

| Framework | Classes |
| --- | --- |
| LangChain (`deboil[langchain]`, langchain-core 1.x) | DeboilRetriever, DeboilEmbeddings, DeboilTransformer; hybrid with EnsembleRetriever |
| LlamaIndex (`deboil[llamaindex]`, llama-index-core 0.14.x) | DeboilRetriever, DeboilEmbedding, DeboilNodeTransform |
| RAPTOR | DeboilRaptorEmbedding: clusters by topic, summaries use the original text |

Each adapter has fewer than 150 lines and a clear install message, and is tested in a separate CI job against the oldest and newest supported versions. A LangChain retriever prototype worked.

### Evaluation harness (`deboil.eval`)

| Dataset | Language | Test | Tuning |
| --- | --- | --- | --- |
| LegalBench-RAG-mini | English contracts | Search (character spans) | None, defaults only |
| STARD | Chinese laws | Search | 1,234 train / 309 test questions |
| JurisTCU | Portuguese (Brazil) | Search, 150 questions | 5-fold cross-validation |
| MultiEURLEX | 23 EU languages | Clustering against EUROVOC labels | – (check licence) |
| FinanceBench sample | English | Search | Local only (CC BY-NC 4.0) |
| SciFact | English science | Do-no-harm check | – |

- Loaders download from the original source into a cache; deboil never ships dataset text.
- One shared chunker per dataset, so all methods see the same chunks.
- Methods: plain BM25 (same code, deboil off), BM25L, BM25+, stop words, frequent-phrase drop, deboil soft and hard, dense, dense on hard text, hybrid, reranker, SAC (LLM-based, optional, cost shown), SAC + deboil.
- Metrics: recall@k, nDCG@10, MRR, DRM, character precision and recall, cluster purity, ARI, NMI, time, memory.
- Statistics: paired bootstrap 95% interval and a paired randomisation test against plain BM25.
- Fairness: tune only on training data, same budget for baselines, targets written in BENCHMARKS.md before the first run.

### Scan report

- Summary with the threshold and its reason; phrase families; a section table sorted by share; a colour side-by-side view (boilerplate grey, protected green, atomic blue); confusable pairs (the largest similarity drops); warnings.
- Formats: terminal (rich), JSON, and one self-contained offline HTML file. Above 2,000 sections the side-by-side view samples 200. `--redact` shows only phrases and counts.
- **Phrase families** turn 6-character runs back into readable phrases and group grammar variants. Prototype results:

| Method | Fine sentence as 1 family | Templates free of topic words |
| --- | --- | --- |
| Raw character runs | No (7 pieces) | No |
| Join gaps ≤ 4 characters | Yes | No |
| Word tokens, 80% rule | No (3 entries) | Yes |
| Word tokens, 60% rule | Yes | No |
| **Two stages (chosen)** | **Yes** | **Yes** |

Two stages: build phrases with the 80% word rule, then join two phrases from the same section only when exactly one word separates them, that word is at least 50% boilerplate, and both phrases appear in the same sections.

### Testing and CI

- Unit tests, property tests (hypothesis), golden tests on the toy sets, rule-pack tests, adapter tests, a 50-question benchmark smoke test, and a speed gate (10,000 sections under 10 s).
- Reference test: deboil with weight 1 and plain length must equal bm25s (Lucene form).
- GitHub Actions: Python 3.11–3.14 on Linux, macOS and Windows; ruff; mypy strict; 90% core coverage.
- Release: a git tag builds the package and uploads it with PyPI Trusted Publishing (no token), after the built wheel is installed and run once in CI. No TestPyPI step.

### Repo and packaging

- `src/deboil/`: config, model, normalise, tokenize, detect, protect, mask, phrases, embed, io, cli, errors, `score/`, `report/`, `rulepacks/`, `adapters/`, `eval/`. Also `tests/`, `examples/` (self-written data only), `docs/`, `benchmarks/`, `.github/`.
- hatchling + hatch-vcs; Python 3.11 or newer; only 4 core dependencies (numpy, regex, pyyaml, typer); extras `cjk`, `langchain`, `llamaindex`, `eval`, `dev`, `all`.
- Documentation site (mkdocs-material) with a “when NOT to use deboil” page. README in English, Chinese and Portuguese.
- 10 good first issues at launch, mostly new rule packs (German, French, Spanish law, US CFR, UK legislation).

## Build plan and go/no-go

Six weeks of building lead to the launch on Feb 1, 2027 at 00:00 UTC; the go/no-go decision on Jan 3, 2027 can stop or redirect the project early.

| Phase | Dates | Work |
| --- | --- | --- |
| Prepare (week 0) | 18–20 Dec | Check GitHub name, repo setup |
| Core + first test (weeks 1–2) | 21 Dec – 3 Jan | Detector, mask, rule packs, soft BM25, eval harness, STARD + LegalBench-RAG-mini |
| **GO/NO-GO GATE** | **3 Jan** | STARD R@100 +2 pts or LegalBench-RAG-mini recall@8 +10% rel., p < 0.05, SciFact < 1 pt, hybrid not worse |
| Measure + 0.1 (weeks 3–4) | 4–17 Jan | Dense + clustering tests (Alex's machine), CLI, release 0.1, soft launch |
| Polish + launch (weeks 5–6) | 18 Jan – 1 Feb | HTML report, adapters, docs, GIF, READMEs; Show HN Mon 1 Feb 00:00 UTC (posts written by Alex) |

Launch work starts only after the gate; if the gate fails, weeks 3–4 go to pivot A or B instead.

**Go/no-go rule.** Go if deboil soft beats plain BM25 with p < 0.05 on at least one of these, SciFact changes by less than 1 point, and hybrid search is not worse:

- STARD Recall@100: +2 points or more.
- LegalBench-RAG-mini recall@8: +10% relative or more.

If neither passes, choose in week 3:

- **Pivot A:** present deboil as a clustering and RAPTOR tool. Needs MultiEURLEX clustering (ARI) to improve in at least 15 of 23 languages.
- **Pivot B:** publish an honest negative-result write-up, then build idea 2 (“Tabula 2”).

**Roles.** Claude writes the code, tests and documentation drafts. Alex reviews every change (about 30 min a day), runs the tests that need his own computer (dense models, Hugging Face), makes the go/no-go decision, and writes and answers all public posts himself (Hacker News bans AI-written or AI-edited comments).

**Roadmap after launch:**

| Version | Content |
| --- | --- |
| 0.1 (week 4) | Core, CLI, terminal report |
| 0.2 (launch) | HTML report, adapters, benchmarks, docs |
| 0.3 | Cross-references, reference collections (`fit(..., reference=...)`), RAGFlow adapter |
| 0.4 | Version diff between two editions of a law or standard |
| 0.5 | Topic guard, `partial_fit` (add sections without fitting again) |


## Decisions log and open questions

Nineteen design decisions are made; nine questions stay open, each with a proposed default to test in weeks 1–3.

**Decided:**

| Decision | Reason |
| --- | --- |
| Name deboil (backup unboiler); Apache-2.0 | Free on PyPI; permissive licence with patent grant |
| Soft mode for search, hard mode for clustering | Hard masking hurt search when the question asks about the boilerplate |
| Normal length by default; length fix optional | The length fix gave the toy gain but cut LegalBench-RAG-mini recall@8 by 24% |
| Hide whole words only (80% rule) | Character masking cut words into pieces |
| n = 6 for all languages | n = 3 and 4 changed normal rules |
| Automatic threshold = most common count, used only when it is a clear template peak | Correct on both toy sets and the lease demo; on real legislation the mode is no peak and flagged 64–94% of tokens, which hurt JurisTCU and clustering |
| IDF from the full text | Content-only IDF was worse |
| Lucene BM25 form; own numpy scorer | Matches bm25s; bm25s has no hook for weights or lengths |
| Rule packs match case-preserved text | Prototype bug 1 |
| Two protection levels: protect and atomic | Prototype bug 2 (amounts) |
| One embedding wrapper for all adapters | No metadata tricks; works for LangChain, LlamaIndex, RAPTOR |
| Embeddings for search use the original text; deboil changes only BM25 | Hard text cut dense recall@8 by 40% on LegalBench-RAG-mini; all seven general-boilerplate ideas failed |
| Preview shows content text | Original text made all penalty hits look identical |
| Two-stage phrase families | Only method that passed both report tests |
| Never ship dataset text | Licences |
| Targets written before the first run | Prevents cherry-picking claims |
| 4 core dependencies; hard text never goes to the LLM | Adoption; safety |
| Document names only for question words absent from the text | ContractNLI 0.762 → 0.914; all name words cost CUAD 6 points |
| Score whole documents next to sections when asked (weight 2; CLI: with `--templates`) | Right document at rank 1 on ContractNLI 0.646 → 0.774 with templates; top-8 recall up on ContractNLI, CUAD and MAUD; hurts STARD, where answers span laws |

**Open questions:**

| Question | Proposed default |
| --- | --- |
| Chinese tokens: single characters or rjieba words? | Decided: character bigrams. rjieba words (`chinese_tokens="words"`) did worse on STARD |
| Final boilerplate weight | Keep 0.2 unless better on both STARD and JurisTCU |
| Count per section or per document? | Decided: per section by default; per document is an option (`--count-by document`, `fit(sections, documents)`). On LegalBench-RAG-mini (rcts, 72 documents) per-document counting with auto dropped the threshold to the floor of 3 and flagged 80% of tokens; weight-only recall@8 +12.9% (p = 0.14) against +11% per section, right document at rank 1 0.81 against 0.87 per section; fixed min_share 0.1 to 0.5 was flat to clearly worse |
| MultiEURLEX licence | Check; if unclear, use EUR-Lex data with the source named |
| Add sections without refitting | 0.1: saved model + warning above 20% new data (built: the model file keeps a 4-byte hash per fitted section; `transform()` warns once when unseen sections pass 20% of the fitted count); `partial_fit` in 0.5 |
| numba or Rust speed-up | Not before users report more than 1 million sections |
| Boilerplate weight inside questions | 1.0; test 0.5 in week 2 |
| Topic guard | Research for 0.5 |
| GitHub name “deboil” | Web search found no project with this name; the GitHub page could not be read (fetch limit), so check github.com/deboil by hand |

## Risk register

The only high-likelihood risk is time; the most damaging ones are small real gains, hidden important text, being unable to explain the code, and claims of cherry-picking. L = low, M = medium, H = high.

| Risk | Likelihood | Impact | Mitigation | Owner | Early warning |
| --- | --- | --- | --- | --- | --- |
| Not enough time | H | M | Claude builds; 30 min review a day; HTML report and adapters can slip to 0.2.1 | Alex | More than 3 days of unreviewed code |
| Real search gains too small | M | H | Go/no-go on 3 Jan; pivot A or B | Alex decides, Claude measures | Week 2 numbers |
| Important text hidden | M | H | Soft mode default; rule packs; allow list; golden tests | Claude | Protected-identifier warnings |
| Alex cannot explain the code | M | H | Review every change; ARCHITECTURE.md | Alex | Cannot answer “why not stop words?” |
| Claims of cherry-picked results | M | H | Pre-registered targets; all baselines; intervals; negative results published; one command reproduces all | Claude | HN comment about baselines |
| No effect on dense search | M | M | Soft BM25 and clustering are the main uses | Alex | Week 3 tests |
| Automatic threshold wrong on real data | M | M | Report shows the reason and warnings; `--min-share` | Claude | Topic words in phrase families |
| HN launch fails | M | M | Monday 00:00 UTC; karma first; hand-written post; other channels | Alex | Not on the front page after 2 h |
| Too much maintenance | M | M | Small core; pinned versions; issue templates | Alex + Claude | More than 20 open issues |
| Dataset licence problems | L | M | Download from source; non-commercial sets local only | Claude | No licence file |
| A big framework adds the same feature | L | M | Ship early; offer adapters upstream; benchmarks and report | Alex | Their release notes |
| GitHub name taken | L | L | Backup name unboiler | Alex (week 0) | github.com/deboil exists |

## Pitch pack

These are drafts and ideas only: Alex must rewrite every public text in his own words, because Hacker News bans AI-written or AI-edited comments. Brackets stay empty until real results exist.

**README first paragraph (draft):** deboil finds wording that repeats across many sections of your documents (legal clauses, template sentences, standard headers) and stops it from confusing your RAG search and clustering. It does not change the text that your LLM reads; it only changes how sections are scored and grouped. It runs locally, needs no LLM calls, and gives the same result every time. On \[BENCHMARK\], it improves \[METRIC\] from \[X\] to \[Y\] (95% CI \[…\]).

**Show HN title ideas:**

- Deboil – stop repeated legal boilerplate from confusing RAG search
- Deboil, an LLM-free fix for template text in RAG retrieval
- I made BM25 ignore boilerplate in contracts and laws

**30-second GIF** (`examples/leases`: 28 self-written rental agreements, 308 sections, built by `scripts/make_leases.py`, with a shared breach paragraph in about half the clauses; real output only, recorded with asciinema or vhs):

| Time | Command | What the viewer sees |
| --- | --- | --- |
| 0–5 s | `pip install deboil` | The install |
| 5–12 s | `deboil scan examples/leases --split heading` | Boilerplate share and the top phrase family |
| 12–25 s | `deboil search examples/leases "what happens if the tenant keeps a pet without permission" --split heading --compare` | Plain BM25 shows general penalty clauses; deboil shows the pet clause first |
| 25–30 s | `deboil scan examples/leases --split heading --format html --out report.html` | The colour report |

## Sources

- [Reuter et al., Towards Reliable Retrieval in RAG Systems for Large Legal Datasets (SAC), NLLP 2025](https://aclanthology.org/2025.nllp-1.3)
- [Berdyugina et al., Reducing Redundancy in RAG through Chunk Filtering, arXiv 2604.24334](https://arxiv.org/abs/2604.24334)
- [ChunkRAG: LLM-Chunk Filtering Method for RAG Systems, arXiv 2410.19572](https://arxiv.org/abs/2410.19572)
- [MultiEURLEX dataset card](https://huggingface.co/datasets/multi_eurlex) and [paper, arXiv 2109.00904](https://arxiv.org/abs/2109.00904)
- [JurisTCU: Brazilian Portuguese legal retrieval dataset, arXiv 2503.08379](https://arxiv.org/abs/2503.08379)
- [JUÁ: benchmark for Brazilian legal retrieval, arXiv 2604.06098](https://arxiv.org/html/2604.06098)
- [STARD (Chinese statute retrieval)](https://github.com/oneal2000/STARD)
- arXiv 2611.20455 (templates hurt BM25 more than dense retrieval), found in the earlier research rounds
- Prototype and toy-test code (workspace): `deboil_proto/deboil.py`, `cli.py`, `phrases_two_stage.py`, `soft_modes.py`, `partial_share_test.py`, `pt_test.py`, `rulepacks/*.yaml`
