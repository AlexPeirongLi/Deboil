# API reference

Only names in `deboil.__all__` are public. Versions 0.x may change the API, with
a note in the changelog.

::: deboil.Deboil

::: deboil.Config

::: deboil.Mask

::: deboil.SoftBM25

::: deboil.Hit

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
