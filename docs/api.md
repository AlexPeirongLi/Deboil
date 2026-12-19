# API reference

Only names in `deboil.__all__` are public. Versions 0.x may change the API, with
a note in the changelog.

::: deboil.Deboil
    options:
      members: [for_templates, fit, transform, fit_transform, scan, save, load]

::: deboil.Config

::: deboil.Mask

::: deboil.SoftBM25

::: deboil.Hit

::: deboil.DocumentHit

::: deboil.document_keys

::: deboil.with_keys

::: deboil.differences.template_differences

::: deboil.differences.DocumentDifferences

::: deboil.hard_text

::: deboil.similarity_matrix

::: deboil.confusable_pairs

::: deboil.reciprocal_rank_fusion

::: deboil.phrase_families

::: deboil.ScanReport

::: deboil.load_rulepacks

## Evaluation

`deboil.eval` compares two search systems on a benchmark. Loaders download from the
original source into `~/.cache/deboil` (or `$DEBOIL_CACHE`); no dataset text ships
with deboil.

```python
from deboil import Deboil, SoftBM25
from deboil.eval import compare, load_stard

benchmark = load_stard("dev")
model = Deboil().fit(benchmark.sections)
plain = SoftBM25(model, weight=1.0).index(benchmark.sections)
soft = SoftBM25(model).index(benchmark.sections)
for result in compare(plain, soft, benchmark, ["recall@100", "mrr@10"]):
    print(result.metric, result.baseline, result.system, result.test.p_value)
```

::: deboil.eval.compare

::: deboil.eval.paired_test

::: deboil.eval.load_stard

LegalBench-RAG-mini reads a local copy of the official data (the download is a
Dropbox folder linked from the benchmark's repository) and measures character
recall with `charrecall@k`, or `document@k` for "an answer document is in the top k":

```python
from deboil.eval import load_legalbench_rag

benchmark = load_legalbench_rag("LegalBench-RAG", chunking="naive")
compare(plain, soft, benchmark, ["charrecall@8", "document@1"])
```

::: deboil.eval.load_legalbench_rag
