# When not to use deboil

deboil helps when many sections of one collection share long stretches of
identical wording. It is the wrong tool when:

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
hidden in your own data, and `deboil check --examples questions.jsonl` tries
both modes on questions you already know the answers to.
