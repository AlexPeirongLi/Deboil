# How it works

deboil follows the fit/transform pattern from scikit-learn. `fit` learns the
boilerplate from the whole collection once. `transform` applies it to any
section, including new ones, and returns a **Mask**, the single source for
search, hard text, similarity and the report.

## 1. Normalise

Text is NFKC-normalised, so full-width and half-width forms match, and
lowercased for detection. An offset map leads back to the original characters,
so everything deboil marks can be shown in your original text.

## 2. Detect

deboil collects every run of 6 characters in each section and counts how many
sections contain it, once per section. The automatic threshold is the most
common count in that histogram, at or above max(3, 1% of sections). Runs that
reach it are boilerplate.

That count only means something when the collection contains a copied
template: then many runs share exactly the same count and the histogram has a
sharp peak. Ordinary repeated wording (common phrases, standard legal terms)
spreads smoothly over many counts instead, and hiding it hurts search. So
deboil uses the count only if it stands out at least 2 times from its
neighbouring bins (`min_prominence=2.0`; `None` or `--min-prominence off`
turns the check off). Otherwise it reports "no template found", hides nothing,
and search works like plain BM25.

`max_flagged_share` (off by default) can also cap the share of tokens hidden.

Character runs work the same way in every language and don't need a word list.

## 3. Protect

[Rule packs](rule-packs.md) keep important text visible even when it repeats:
standard codes and article references are never hidden. Amounts and dates are
hidden only as a whole unit, never cut in half.

## 4. Mask

A word counts as boilerplate only if at least 80% of its characters are covered,
so words are never cut into pieces. Chinese is scored with overlapping
character pairs, like Lucene's CJK analyzer; a pair is boilerplate only if both
characters are covered.

With `Deboil(chinese_tokens="words")` and `pip install "deboil[cjk]"`,
Chinese is segmented into words with rjieba instead.

## 5. Score

Soft BM25 uses the Lucene formula with two changes:

- a boilerplate occurrence counts 0.2 instead of 1;
- with `length="content"`, section length counts only words that are not
  boilerplate, so a long clause made mostly of standard wording is not penalised
  for its length. This helped on small test sets but hurt on LegalBench-RAG, so
  the default counts every word (`length="plain"`).

IDF comes from the full text. With `weight=1.0, length="plain"` the scores
are exactly those of plain Lucene BM25 (tested against bm25s).

The question is never masked: if someone asks about the boilerplate itself
("what is the fine?"), those words still score, just less.

## 6. Score whole documents (optional)

Pass the source document of each section (`documents=` in Python; the input
file in the CLI with `--templates`) and whole documents are scored too, with
the same formula and IDF counted over documents. A section's final score is

    section score / best section score + 2 × document score / best document score

The words that tell look-alike documents apart (names, addresses, products) are
spread over many sections, so a single section rarely has enough of them; the
document does. `section_weight=1.0` turns the template down only for the
document scores, so passages inside the chosen document are ranked on their
full wording.

As a fallback, a question word that occurs in no section but in exactly one
document name ("DoiT" and `DoiT-ICN-NonDisclosure-Agreement.txt`) points to that
document. Words found in the text never use the names.
