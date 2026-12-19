# deboil

Legal codes, contracts, standards and policies repeat the same sentences across
hundreds of sections: penalty clauses, governing-law clauses, "unless otherwise
agreed". Keyword search and clustering treat that shared wording as signal, so
unrelated sections look alike, and long clauses get lower BM25 scores than they
deserve.

deboil finds the wording that repeats across your collection and:

- **turns it down in search** (soft mode): boilerplate words count 0.2 instead
  of 1, so they no longer drown out the words that make a section different;
- **removes it for clustering and embeddings** (hard mode), so sections group
  by topic rather than by template.

Your LLM always gets the original text. deboil only changes scoring and grouping.

```python
from deboil import Deboil, SoftBM25

model = Deboil().fit(sections)
hits = SoftBM25(model).index(sections).search("what is the fine for missing inspections?", k=8)
```

On two small self-written test sets, the right section came first for 8 of 8
questions instead of 2 (Chinese) and 4 of 8 instead of 0 (Portuguese). Results on
public benchmarks will be published here before the first release.

- No LLM calls, no GPU, the same result every time.
- Four dependencies: numpy, regex, PyYAML, Typer.
- Works in any language; Chinese is scored with character pairs.
