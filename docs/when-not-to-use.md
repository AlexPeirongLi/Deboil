# When not to use deboil

deboil helps when many sections of one collection share long stretches of
identical wording. It is the wrong tool when:

- **The collection has no copied template.** Most legislation repeats common
  phrases in a smooth spread rather than one copied block. deboil detects this
  and changes nothing; forcing `--templates` on statutes and case law made
  search worse in every test.
- **Answers span several documents.** Document scores push the best-matching
  document's sections up. When an answer needs sections from several documents
  (articles from several laws), leave `documents=` out and don't use
  `--templates`: on STARD this cut recall@100 from 0.651 to 0.587.
- **Document names are hashes, numbers or misleading.** With document scores,
  names are read as a fallback; pass `match_document_names=False`.

- **Sections don't repeat each other.** News, essays, scientific abstracts and
  chat logs have little shared wording; deboil will find little and change
  little. Run `deboil scan` first: a mean share near 0% means you don't need it.
- **The collection is tiny.** Below 20 sections there is not enough evidence to
  tell boilerplate from coincidence, and below 200 the automatic threshold is
  unreliable. Set `min_share` by hand or skip deboil.
- **The repeated wording is what people search for.** If users mostly ask about
  the standard clause itself, soft mode still scores it, but at 0.2. Compare with
  `deboil search --compare` before switching.
- **Sections are mostly boilerplate with a few changed numbers.** Templates
  filled in with different amounts or dates are best handled by extracting the
  fields, not by search.
- **You need to show users cleaned text.** Hard text is for scoring and grouping.
  It can read oddly and must never be passed to an LLM or shown as a quote.

If you are unsure, `deboil scan --format html` shows exactly what would be
hidden in your own data.
