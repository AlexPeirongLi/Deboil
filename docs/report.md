# Down-weighting repeated wording: no gain on general legal search, a clear gain on template-heavy collections

December 2026

## Summary

deboil finds wording that repeats across many sections of a document collection and reduces its
influence on BM25 search and on clustering. It was designed as a general tool for legal text. This
report shows that it is not one, and where it does work.

**General legal search and clustering: a negative result.** Before running on real data we fixed
the success criteria in advance. On five real legal benchmarks in three languages, every
pre-registered test failed:

| Test | Criterion | Result |
| --- | --- | --- |
| STARD (Chinese statutes), Recall@100 | +2 points, p < 0.05 | +0.49 points, p = 0.49 |
| LegalBench-RAG-mini (English contracts), recall@8 | +10% relative, p < 0.05 | −24.0%, p = 0.003 |
| LegalBench-RAG held-out, recall@8, best variant | +10% relative, p < 0.05 | +4.6%, p = 0.60 |
| JurisTCU (Brazilian case law), nDCG@10, best variant | positive, p < 0.05 | −0.0225, p = 0.0007 |
| MultiEURLEX clustering (23 languages), ARI | better in ≥ 15 languages | better in 0 |

Statutes and case law repeat themselves in a smooth spread of common legal phrases, not in
copied blocks. Counting character 6-grams across such a collection does not separate template
text from ordinary domain language: the document-frequency curve has no "template peak", so any
threshold either flags almost nothing (no effect) or most of the text (harm). And in general legal
search the repeated terms are often exactly what the question asks about.

**Template-heavy collections: a consistent positive.** Where many documents really are filled-in
copies of one template, the copied wording is noise, and down-weighting it helps. In ContractNLI,
where dozens of NDAs share a template, the top search result comes from the right document
roughly twice as often (0.21 to 0.62 on held-out questions, p < 0.0001), and the effect held on
every sample and chunking we ran. It does not carry over to passage-level recall.

A pre-registered replication on 500 fresh NDA questions confirmed it: 0.32 to 0.65 (section 8).
In contract sets where documents are already easy to tell apart (merger agreements, CUAD) there is
nothing to gain, and passage recall did not improve anywhere. The automatic detector could not tell
template-heavy collections from others, so the feature is an explicit opt-in. A follow-up that
also scores whole documents reached 0.77 on the same questions and raised passage recall from 0.09
to 0.45, but most of that gain comes from document scoring itself, not from boilerplate handling,
and document scoring hurts on statutes (section 8.1).

deboil is therefore repositioned as a document-disambiguation aid for collections built from
shared templates (NDAs, leases, standard agreements), not as a general fix for legislation.

We publish the negative half because the idea is intuitive, the toy evidence looked strong, and
the failure mode is general enough that others building similar filters may run into it.

## 1. Motivation

Legal and regulatory collections repeat themselves. Chinese national standards end clauses with
the same compliance formula; Portuguese laws repeat penalty wording; NDAs are filled-in copies of
a handful of templates. Two problems seemed to follow:

1. **Search.** Repeated wording makes clauses long, so BM25's length normalisation lowers their
   scores, and shared phrases make unrelated sections match the same queries.
2. **Grouping.** Clustering and RAG summary trees group sections by the template they share
   rather than by what they are about.

Existing tools do not address this. Web boilerplate removers (trafilatura and similar) strip menus
and footers from HTML, not repeated wording inside the real text. The closest published method,
Summary-Augmented Chunking (Reuter et al., NLLP 2025), names the related failure "document-level
retrieval mismatch" and fixes it by adding an LLM-written summary of the document to every chunk.
deboil aimed to do the same job locally, deterministically and without LLM calls, and to plug
into existing RAG frameworks.

The LLM always receives the original text. deboil only changes scoring and grouping.

## 2. Method

**Detection.** Text is NFKC-normalised and lowercased. For each section we collect its set of
character 6-grams (each counted once per section) and build a document-frequency histogram over
the collection. A 6-gram is boilerplate if it appears in at least a threshold number of sections.
The automatic threshold (`min_share="auto"`) is the most common count in the histogram above a
floor of max(3, 1% of sections), on the assumption that a template used N times produces a peak
at N.

**Masking.** A character is covered if it falls inside any boilerplate 6-gram. A word is flagged
only if at least 80% of its characters are covered, so words are never cut in half. Chinese is
masked per character and scored on overlapping character bigrams. Rule packs protect identifiers
(standard codes, article references) from ever being flagged, and treat amounts and dates as
atomic units that are flagged only as a whole.

**Soft mode (search).** Lucene-form BM25 (k1 = 1.5, b = 0.75, no (k1 + 1) factor) with IDF from
the full text. Flagged tokens contribute with weight 0.2. In the original design, section length
counted only unflagged tokens ("content-only length"); on the toy sets this length fix produced
most of the gain. Queries are never masked.

**Hard mode (clustering).** Flagged tokens are removed before building features.

**Implementation checks.** With weight 1 and plain length, our scorer matches bm25s 0.3.17 in
Lucene mode exactly. The library and the benchmark scorer agree to within 5 × 10⁻⁷, and both
reproduce the toy-set numbers above.

## 3. Datasets

| Dataset | Language | Task | Size used | Metric |
| --- | --- | --- | --- | --- |
| [STARD](https://github.com/oneal2000/STARD) | Chinese | statute retrieval for lay questions | 55,348 articles; dev 308 questions, train 1,235 | Recall@100 |
| [LegalBench-RAG](https://github.com/zeroentropy-ai/legalbenchrag) mini | English | passage retrieval in contracts (ContractNLI, CUAD, MAUD, PrivacyQA) | 72 documents, 776 questions | character recall@8 |
| LegalBench-RAG held-out | English | same, unseen questions | 321 documents, 582 questions | character recall@8 |
| [JurisTCU](https://arxiv.org/abs/2503.08379) | Portuguese | case-law retrieval | 16,045 documents, 150 queries | nDCG@10 |
| [MultiEURLEX](https://arxiv.org/abs/2109.00904) | 23 EU languages | clustering of EU laws by EUROVOC topic | 2,000 laws per language | ARI (k-means, k = 21, 5 seeds) |

LegalBench-RAG was chunked two ways: the official recursive character splitter ("rcts", 500
characters) and fixed 500-character slices ("naive"). STARD indexes article content only, as in
the official BM25 baseline. No dataset text is stored in the repository; loaders download from
the original sources.

## 4. Pre-registered gates

All criteria were written down before the corresponding run. Each comparison is against plain BM25
on the same tokens, using a two-sided paired randomization test (20,000 sign flips) with a
bootstrap 95% confidence interval of the per-query difference.

1. **Main gate**, design defaults (weight 0.2, content-only length, automatic threshold): STARD
   dev Recall@100 +2 points, or LegalBench-RAG-mini recall@8 +10% relative, with p < 0.05. The
   SciFact and hybrid-search checks were to follow only if a primary test passed.
2. **Held-out LegalBench-RAG**, written after the main gate failed and an exploratory variant
   looked promising: weight 0.2 with normal length ("weight-only"), naive chunks, recall@8 +10%
   relative with p < 0.05, on 194 unseen questions per subset.
3. **JurisTCU**: weight-only nDCG@10 better than plain BM25 with p < 0.05.
4. **Pivot A (clustering)**: on MultiEURLEX, hard text beats original text on ARI in at least 15
   of 23 languages.

The design's rule was: if the main gate fails, try Pivot A; if that fails too, publish a
negative-result write-up (this document).

## 5. Results

### 5.1 Main gate

| Gate | Plain BM25 | deboil soft (default) | Difference | p |
| --- | --- | --- | --- | --- |
| STARD dev, Recall@100 | 0.6480 | 0.6529 | +0.49 points (CI −0.32 to +1.62) | 0.49 |
| LegalBench-RAG-mini, recall@8, rcts | 0.0806 | 0.0613 | −24.0% relative | 0.003 |
| LegalBench-RAG-mini, recall@8, naive | 0.0995 | 0.0834 | −16.2% relative | 0.02 |

Both primary tests fail, and the LegalBench-RAG result is significantly worse than doing nothing.

### 5.2 Ablation: which part hurts

LegalBench-RAG-mini, rcts chunks, automatic threshold (exploratory):

| Variant | recall@8 | vs plain | p |
| --- | --- | --- | --- |
| Plain BM25 | 0.0806 | | |
| Weight 0.2 + content-only length (default) | 0.0613 | −24.0% | 0.003 |
| Weight 0.2, normal length ("weight-only") | 0.0895 | +11.0% | 0.15 |
| Content-only length, weight 1 | 0.0456 | −43.4% | < 0.001 |
| Weight 0.2 + weighted length (content + 0.2 × boilerplate) | 0.0822 | +2.0% | 0.78 |

The length fix that drove the toy results is the harmful part. When a chunk is mostly flagged, its
content-only length is tiny, so a single matching word saturates the BM25 term and the chunk jumps
to the top. On naive chunks, weight-only gave +19.6% (p = 0.003). This was chosen after seeing the
data, out of about a dozen variants, so we tested it again on fresh data (5.3, 5.4).

### 5.3 Held-out LegalBench-RAG

| recall@8 | Plain | Weight-only | Rel. | p | Weighted length | Rel. | p | Default | Rel. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive (primary) | 0.0515 | 0.0539 | +4.6% | 0.60 | 0.0600 | +16.4% | 0.15 | 0.0580 | +12.6% |
| rcts | 0.0299 | 0.0339 | +13.4% | 0.41 | 0.0303 | +1.4% | 0.93 | 0.0251 | −16.1% |

The primary test fails. Recall in a 321-document corpus is low for every system (about 93% of
questions score zero under all of them), so this test has little power; but the large exploratory
gain did not reappear.

### 5.4 JurisTCU

| nDCG@10 | All queries | G1 log | G2 keywords | G3 sentences | vs plain | p |
| --- | --- | --- | --- | --- | --- | --- |
| Plain BM25 | 0.4578 | 0.2810 | 0.5584 | 0.5340 | | |
| Weight-only (primary) | 0.4354 | 0.2760 | 0.5121 | 0.5181 | −0.0225 | 0.0007 |
| Default | 0.3991 | 0.2581 | 0.4752 | 0.4640 | −0.0587 | < 0.0001 |
| Weighted length | 0.4354 | 0.2723 | 0.5081 | 0.5259 | −0.0224 | 0.0005 |

The primary test fails in the wrong direction, in every query group. JurisTCU's judgments were
pooled from BM25-style engines, which favours systems that rank like the pool and may exaggerate
the drop; it cannot turn it into a gain.

### 5.5 MultiEURLEX clustering (Pivot A)

Hard text beats the original in **0 of 23 languages**. Mean ARI falls from 0.074 to −0.020, and
the mean label overlap between each law and its 10 nearest neighbours falls from 0.626 to 0.444.
The detector flags 94–97% of tokens in every language, so the hard text is nearly empty. An
exploratory follow-up on English, German and French with stricter thresholds (49–64% flagged)
brought ARI close to the original (0.068 vs 0.071) but not above it.

### 5.6 Other things we tried

None of these were gates; they were attempts to find a setting that works.

- **Fixed thresholds on STARD** (train split, 1,235 questions). Flagging 5% to 30% of tokens moved
  Recall@100 by between −0.37 and +0.20 points, none significant. Hiding flagged tokens
  completely (weight 0) was never better and was significantly worse at the lowest threshold
  (−1.20 points, p = 0.03).
- **Fixed thresholds on LegalBench-RAG** (5, 10, 20% of chunks): −6.4%, −8.0%, −4.8%.
- **One detector per LegalBench-RAG subset**: −23%, because small subsets get thresholds of 4–6
  chunks.
- **Counting per document instead of per section**: weight-only recall@8 +12.9% (p = 0.14).
- **STARD with the law name prepended to each article**: +0.57 points, p = 0.31.
- **Chinese word segmentation (rjieba) instead of character bigrams**: plain BM25 got worse (dev
  Recall@100 0.6259 vs 0.6513), and deboil had no effect with either tokenizer.

## 6. Root cause

**The automatic threshold looks for a peak that does not exist.** On the toy sets, each template
was used in exactly 8 of 40 sections, so the document-frequency histogram had a clear bump at 8.
On every real corpus the histogram simply decays. "The most common count above the floor" then
lands on the floor itself or on noise:

| Corpus | Automatic threshold | Share of tokens flagged |
| --- | --- | --- |
| STARD | 718 articles | 5% |
| LegalBench-RAG-mini | 341 chunks (the 1% floor) | 64% |
| JurisTCU | 163 documents (the 1% floor) | 94% |
| MultiEURLEX | per language | 94–97% |

At 5% the flagged phrases (on STARD: "依法追究刑事责任", "县级以上人民政府", list markers) rarely decide
a query, and soft mode changes the result for only 2–3 of 308 questions. At 64% or more, ordinary
contract or case-law language counts as boilerplate.

**No threshold fixes it.** A sweep with weight-only scoring shows that the effect is predicted by
the flagged share, not by any property of templates:

| Dataset | Flagged share and effect |
| --- | --- |
| STARD train, Recall@100 | 0–5% flagged: no change |
| LegalBench-RAG-mini, recall@8 | ≤ 23%: no change; 38–55%: about zero; 64%: +10% |
| JurisTCU, nDCG@10 | 26%: +0.001; 46%: −0.007; 60–94%: −0.019 to −0.033 (p < 0.001) |

Every gain we saw needed most of the text flagged. At that point deboil is not removing
boilerplate; it is acting as a second, harsher IDF that pushes down common domain words. That
happens to help in one collection and hurts in another. Below roughly 25% flagged, deboil is
harmless and does nothing.

The underlying problem is that frequency alone cannot tell a template from a domain. In a
contract collection, "the receiving party shall" and "governing law" are both shared by hundreds
of sections, but only one of them is template text in any useful sense, and the frequency
statistics look the same. The toy sets hid this because we wrote them with a clean split between
template phrases and content.

**Why the toy results misled us.** The toy sets had 40 sections, one question style, templates at
an exact and uniform count, and settings chosen by the people who wrote the data. Each of those
favours the method. The length fix in particular looked like the main source of gain on toy data
and turned out to be the main source of harm on real data.

## 7. Where it works: finding the right document in template-heavy collections

One effect was consistent across both LegalBench-RAG samples and both chunkings: how often the
top-ranked chunk comes from the correct document ("right document at rank 1").

| Sample, chunking | Plain | Weight-only | Default | ContractNLI: plain → weight-only |
| --- | --- | --- | --- | --- |
| mini, rcts | 0.750 | 0.870 | 0.679 | 0.361 → 0.722 |
| mini, naive | 0.771 | 0.831 | 0.683 | 0.402 → 0.716 |
| held-out, rcts | 0.720 | 0.861 | 0.667 | 0.211 → 0.619 |
| held-out, naive | 0.771 | 0.869 | 0.716 | 0.340 → 0.629 |

All weight-only differences have p < 0.0001. The gain is concentrated in ContractNLI, where
dozens of NDAs are copies of the same template. Down-weighting the shared wording lets the few
distinctive words in the question (usually party names) pick the right NDA. MAUD and CUAD are
already near 1.0 for plain BM25, so there is no room to improve. The design default (with
content-only length) makes this metric worse in every run.

This is the same document-level retrieval mismatch that Summary-Augmented Chunking addresses with
an LLM summary per document; here it is reduced without any LLM call. Three caveats limit what it
shows:

- The metric was not pre-registered for these runs. It was noticed during the exploratory
  LegalBench-RAG runs; the held-out samples were a genuine second look, and section 8 is the
  formal, pre-registered test.
- It does not translate into better passage recall: choosing the right NDA does not mean choosing
  the right clause within it.
- It depends on most of the text being flagged (64% on LegalBench-RAG), the same regime that is
  harmful on JurisTCU. It is a property of template-heavy collections, not a general search gain.

## 8. Template-heavy collections: a pre-registered replication

The result in section 7 suggests a narrower claim: deboil helps when a large share of the
collection is copied from a small number of templates. We tested that claim on four contract
collections chosen for heavy template reuse, with the protocol written down before the run.

**Setup.** Each collection is indexed on its own, as a user would index it:

- ContractNLI: all 95 NDAs (3,307 chunks).
- MAUD: 134 merger agreements.
- CUAD: all 462 commercial contracts.
- ACORD (The Atticus Project): 3,931 clauses, with the test-split queries.

For the first three, the questions are fresh: up to 500 per collection, none of them used in any
earlier run. Systems: plain BM25; weight-only scoring (weight 0.2, plain length, automatic
threshold); and the same with the 25% flagged-share cap. Primary metric: right document at rank
1 (nDCG@10 for ACORD, which is clause retrieval). Secondary: passage recall@8. Same paired
randomization test as above.

| Collection | Flagged | Plain | Weight-only | p | Capped (25%) |
| --- | --- | --- | --- | --- | --- |
| ContractNLI NDAs, right document@1 | 78% | 0.320 | **0.646** | < 0.0001 | 0.390 |
| ContractNLI, passage recall@8 | | 0.088 | 0.086 | 0.84 | 0.088 |
| MAUD, right document@1 | 63% | 0.996 | 0.996 | | 0.996 |
| MAUD, passage recall@8 | | 0.0033 | 0.0004 | 0.06 | 0.0017 |
| CUAD, right document@1 | 56% | 0.976 | 0.972 | 0.68 | 0.976 |
| CUAD, passage recall@8 | | 0.0425 | 0.0430 | | 0.0396 |
| ACORD, nDCG@10 | 90% | 0.109 | 0.097 | 0.28 | 0.108 |

**The NDA result replicates.** On 500 fresh questions, weight-only scoring doubles how often the
top result comes from the right NDA, from 0.32 to 0.65 (95% CI of the difference +0.28 to +0.37;
166 questions improve, 3 get worse). The 25% cap, which makes deboil safe on general legal text,
keeps only about a fifth of the gain (0.39).

**Elsewhere there is nothing to gain.** In MAUD and CUAD, plain BM25 already finds the right
document 98–100% of the time, because questions name the parties. ACORD, where short queries use
standard clause wording, gets slightly worse (not significant). Passage recall does not improve in
any collection, and on MAUD it falls close to significance (p = 0.06).

**The automatic detector cannot tell when to switch on.** We also tested a gate, added after the
protocol was fixed but run on the same questions, that turns deboil on only when the
document-frequency histogram shows a clear template peak. It found no peak in any of the four
collections, including the NDAs: even in a set of 95 NDAs built from shared templates, the counts
fall away smoothly from the floor. Whether a collection is template-heavy cannot be read off this
statistic, so the user has to say so.

### 8.1 Follow-up: scoring whole documents

The words that tell near-identical documents apart (party names, addresses) are spread across many
sections, so no single section carries enough of them. A follow-up therefore scored whole
documents with the same BM25 formula (term counts and lengths summed per document, IDF over
documents) and combined the two scores:

    section score / best section score + 2 × document score / best document score

The weight of 2 was tuned on the 477 ContractNLI questions not used in the replication, and then
tested once on the same 500 fresh questions. Unlike the replication above, this protocol was not
written down in advance; an independent re-run reproduced every number below.

| ContractNLI (500 fresh questions) | Right document@1 | Passage recall@8 |
| --- | --- | --- |
| Plain BM25 | 0.320 | 0.088 |
| Template masking (weight-only) | 0.646 | 0.086 |
| Plain BM25 + document scores | 0.680 | 0.446 |
| Template masking + document scores | **0.774** | **0.448** |

All differences against plain BM25 have p < 0.001, except passage recall for template masking
alone. On CUAD, document scores raise passage recall from 0.043 to 0.094 (p < 0.001), and on MAUD
from 0.003 to 0.022; adding template masking on top lowers both (CUAD 0.068, MAUD 0.002).

Attribution matters here. **Most of the gain comes from document-level scoring, a standard
retrieval technique that has nothing to do with boilerplate** and works with plain BM25. Template masking adds about 9 points of
right-document@1 on top of it on the NDAs, and nothing to passage recall. About 20% of the
ContractNLI questions name parties that appear only in the file name, not the text, so text-only
scoring tops out near 0.8.

Two further settings were tried on the same questions:

- **Plain section scores under template-aware document scores** (masking used only when scoring
  whole documents): right document@1 0.762, passage recall@8 0.503 on ContractNLI; CUAD passage
  recall 0.096 (against 0.068 with masking at both levels).
- **A file-name fallback**, used only for question words that occur in no document text and in
  exactly one file name: right document@1 0.914, passage recall@8 0.603 on ContractNLI. It never
  fired on CUAD or MAUD. This gain says as much about the benchmark as about the method:
  ContractNLI questions name parties taken from the file names, which real users may or may not do.

**Document scoring is not a general improvement.** On STARD, where the answers to one question
are often spread over several laws, it lowered Recall@100 from 0.651 to 0.587 (p = 0.001). It helps when each
question has one source document among many look-alikes, and should be used only then.

### 8.2 Group-local detection (pre-registered)

The root cause in section 6 suggested one more detector: instead of counting repeats across the
whole collection, first group near-copies and flag only the wording shared inside each group.
The protocol was fixed in advance. Documents were grouped with MinHash (128 permutations, LSH with
32 bands of 4 rows, Jaccard similarity at least 0.5, groups of at least 3), and a 6-gram was
flagged if it appeared in at least half of a group.

**It fails.** Group-local flagging is never better than plain BM25 on any collection. It is
significantly worse on MAUD (right document@1 0.996 → 0.954, p < 0.0001), and with a looser
grouping (Jaccard 0.3) also on CUAD (0.976 → 0.944) and ACORD (nDCG@10 0.109 → 0.094, p = 0.02).
A variant that counts each group once behaves almost exactly like the template preset: it keeps
the NDA gain (0.32 → 0.646) and the JurisTCU loss (nDCG@10 0.458 → 0.436).

The reason is simple: real collections contain few near-copies at the document level. The 95
ContractNLI NDAs form no groups at all, even at Jaccard 0.3. They share clauses and phrasing, but
each one is assembled and edited enough that whole-document similarity stays low.

## 9. What changes in the library

- **Safe by default.** With default settings, deboil leaves search equal to plain BM25 unless a
  clear template peak is found, which on every real collection we tested means it stays off.
- **An explicit switch for template collections.** `Deboil.for_templates()` in Python, or
  `--templates` on the command line, uses the automatic threshold without the gate or the cap,
  with weight 0.2 and plain length. It is documented
  for one job: many documents built from the same template (NDAs, leases, standard agreements),
  where it helps find the right document, not the right passage.
- **Document scores, opt-in.** When the source document of each section is known, section
  scores can be combined with whole-document scores (`SoftBM25.index(sections, documents=...)`,
  with an optional file-name fallback). This is independent of boilerplate detection, gave the
  largest gains in section 8.1, and stays off by default because it hurts when answers span
  several documents.
- The default section length is the plain token count. Content-only length is no longer used.
- The scan report, which shows which phrases repeat and how often, remains a working tool for
  inspecting a collection. Its value does not depend on the retrieval results.

We do not claim that deboil improves retrieval or clustering on general legal collections, or
that template masking improves passage-level retrieval anywhere.

## 10. Limitations of this study

- Only sparse retrieval (BM25) was tested. The effect on dense or hybrid retrieval is unknown.
- The official LegalBench-RAG download is hosted on Dropbox, which our test environment could not
  reach. We used a public GitHub copy and verified it: the four benchmark files match the official
  byte sizes, and every ground-truth span reproduces its stored answer text.
- JurisTCU's pooled judgments favour BM25-like rankings.
- MultiEURLEX clustering used TF-IDF features and k-means only.
- All runs used one library and one set of tokenizers. Besides collection-wide frequency, we
  tested only one other detector (group-local flagging, section 8.2). Clause-level alignment or a
  learned detector might behave differently.

## 11. Lessons

1. **Toy data validates code, not methods.** Our toy sets were useful for finding bugs (they
   found three) and useless as evidence of effect size.
2. **Pre-registration paid for itself.** The weight-only variant looked like a +19.6% win
   (p = 0.003). Without a fixed held-out test we would likely have reported it.
3. **Check the flagged share first.** Any frequency-based filter should report what fraction of
   the text it touches. Ours went from 5% to 97% across corpora with the same default, and that
   number predicted the outcome better than anything else.
4. **Domain language is repetitive by nature.** In legal text, frequency across a collection
   measures how legal the text is, not how templated it is. A boilerplate filter only has
   something to find where documents are actually copied from a shared template.

## Reproducing

Per-query results for every run, the pre-registration notes with their timestamps, and the
benchmark scripts are kept with the project. The evaluation harness (`deboil.eval`) includes the
STARD and LegalBench-RAG loaders and reproduces the numbers above. No dataset text is
redistributed; all loaders download from the original sources.

## References

- Reuter et al. Towards Reliable Retrieval in RAG Systems for Large Legal Datasets
  (Summary-Augmented Chunking). NLLP 2025. <https://aclanthology.org/2025.nllp-1.3>
- Pipitone and Alami. LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation in the Legal
  Domain. 2024. <https://arxiv.org/abs/2408.10343>
- Su et al. STARD: A Chinese Statute Retrieval Dataset. 2024. <https://github.com/oneal2000/STARD>
- JurisTCU: a Brazilian Portuguese information retrieval dataset with query relevance judgments.
  <https://arxiv.org/abs/2503.08379>
- Chalkidis et al. MultiEURLEX: A multi-lingual and multi-label legal document classification
  dataset for zero-shot cross-lingual transfer. EMNLP 2021. <https://arxiv.org/abs/2109.00904>
