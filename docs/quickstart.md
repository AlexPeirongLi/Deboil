# Quick start

## Install

```bash
pip install deboil
```

Python 3.11 or newer. Optional extras: `deboil[langchain]`, `deboil[llamaindex]`,
`deboil[pdf]` and `deboil[docx]` (read PDF and Word files).

## See what repeats

```bash
deboil scan my-sections.jsonl
deboil scan my-sections.jsonl --format html --out report.html
```

The report shows the threshold deboil chose and why, the repeated phrases grouped
into families, the pairs of sections that look alike mainly because of
boilerplate, and every section with its boilerplate share.

## Compare search results

```bash
deboil search my-sections.jsonl "your question" --compare
```

This shows plain BM25 and deboil side by side.

## Use it from Python

```python
from deboil import Deboil, SoftBM25

model = Deboil().fit(sections)          # learn the boilerplate once
model.save("collection.deboil")         # optional: reuse it later

index = SoftBM25(model).index(sections, ids=section_ids)
for hit in index.search("your question", k=8):
    print(hit.id, hit.score, sections[hit.position])

masks = model.transform(sections)       # one Mask per section
hard = [mask.hard_text() for mask in masks]   # for clustering and embeddings only
```

`fit` needs at least 5 sections and warns below 20. The automatic threshold
works best from about 200 sections; below that, consider `Deboil(min_share=0.1)`.
