# Architecture

deboil is about 2,400 lines of Python in `src/deboil`. This page follows one
section of text through the code.

```
sections ─► normalise ─► detect ─────────► model file (save/load)
                            │
section ──► normalise ─► hide_characters ─► Mask ─┬─► SoftBM25 (search)
                ▲            ▲                    ├─► hard_text (embeddings, clustering)
                │        rule packs               ├─► similarity / confusable pairs
           offset map   (protect.py)              └─► scan report (terminal, JSON, HTML)
```

## Fit: learning the boilerplate

`Deboil.fit(sections)` in `model.py`:

1. **`normalise.py`** turns each section into NFKC text, lowercased. It keeps
   two arrays, `starts` and `ends`, that map every normalised character back to
   the original text. NFKC runs per grapheme cluster, so an accented letter
   typed two ways gives the same result.
2. **`detect.py`** collects every 6-character run of each section into a set,
   so a run counts once per section, and counts how many sections contain each
   run. `choose_threshold` picks the most common count at or above
   max(3, 1% of sections). Runs that reach the threshold are the boilerplate.
3. The result is a `Detection`: the threshold, a sentence explaining it, and
   the sorted boilerplate runs. `save()` writes these with the config as sorted
   JSON, so the same input always gives the same file.

## Transform: one Mask per section

`Deboil.transform(sections)` calls `build_mask` in `mask.py` for each section:

1. **`hide_characters`** marks every normalised character that a boilerplate
   run covers (`detect.covered_characters`). Then the rule packs un-hide text,
   in this order:
   - `protect` matches are always visible (codes, article references);
   - `atomic` matches stay hidden only if *every* character is hidden
     (amounts, dates), so a number is never half-hidden;
   - `allow` phrases are always visible.

   Rule patterns run on the case-preserved text; detection uses the lowercased
   text. Both have the same length, so the offsets agree.
2. **`tokenize.py`** splits the lowercased text into scoring tokens: words for
   spaced languages, overlapping character pairs for Chinese. `term_flags`
   marks a word as boilerplate if at least 80% of its characters are hidden,
   and a Chinese pair only if both characters are.
3. The **`Mask`** holds the original text, the tokens, a flag per token, each
   token's span in the original text, the protected and atomic spans, and the
   boilerplate share. It is frozen; everything downstream reads it.

## Using the Mask

- **`score/bm25.py`**: `SoftBM25.index_masks` counts each token
  (`1` normally, `weight` if boilerplate), measures section length
  (all tokens by default, or content tokens only with `length="content"`), and precomputes
  Lucene BM25 scores. They are stored as compressed sparse rows: for token
  `t`, the sections and scores are `indices[indptr[t]:indptr[t+1]]` and
  `data[...]`. A query adds up the rows of its tokens. The query is never masked.
- **`Mask.hard_text()`** cuts each run of boilerplate tokens, with the
  punctuation that follows it, out of the original text. It is for embeddings
  and clustering only, never for the LLM.
- **`similarity.py`** builds TF-IDF vectors from the tokens (with or without
  boilerplate) or calls your embedder on hard text, then takes cosine
  similarity. `confusable_pairs` lists pairs whose similarity drops most when
  boilerplate is left out.
- **`phrases.py`** turns hidden characters back into readable phrases (runs of
  at least four boilerplate words, joined across one half-boilerplate word) and
  groups grammar variants into families by the overlap of their 6-character runs.
- **`report/`** collects all of this into a `ScanReport` and renders it as
  JSON or a self-contained HTML page; `cli.py` renders the terminal version.

## Around the core

| Module | Role |
| --- | --- |
| `config.py` | All settings with their defaults and range checks |
| `errors.py` | `DeboilError` and its subclasses |
| `protect.py` | Loads and checks rule packs (examples, tests, amount warning) |
| `rulepacks/*.yaml` | Built-in rule packs |
| `split.py`, `io.py` | Reading .txt/.md/.jsonl/.csv and splitting documents into sections |
| `cli.py` | The `deboil` command (Typer) |
| `embed.py`, `adapters/` | LangChain and LlamaIndex wrappers |
| `score/fusion.py` | Reciprocal Rank Fusion for hybrid search |

## Where to start reading

1. `tests/test_golden.py`: what deboil must achieve.
2. `mask.py`, `hide_characters`: where every decision is made.
3. `score/bm25.py`, `index_masks`: how the decision changes ranking.
