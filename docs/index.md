# deboil

Collections built from copied templates (contracts from one model agreement,
leases, policies, standard forms) confuse keyword search: every document shares
most of its wording, so the right one is buried among look-alikes and unrelated
clauses look the same. deboil finds the copied template wording and:

- **turns it down in search** (soft mode): template words count 0.2 instead of
  1, so the few words that make a document different decide the ranking;
- **scores whole documents** next to sections, so the sections of the right
  document come first;
- **removes it for clustering and embeddings** (hard mode), so sections group
  by topic rather than by template.

Your LLM always gets the original text. deboil only changes scoring and grouping.

```python
from deboil import Deboil, SoftBM25

model = Deboil.for_templates().fit(sections)
engine = SoftBM25(model, section_weight=1.0).index(sections, documents=file_names)
hits = engine.search("how much notice ends the Dunmore agreement?", k=8)
```

## Results

On 95 ContractNLI non-disclosure agreements (500 fresh questions), with text
alone:

| | Right document first | Top-8 character recall |
| --- | --- | --- |
| Plain BM25 | 32.0% | 8.8% |
| deboil, templates + document scores | 76.2% | 50.3% |
| … and document names as a fallback | 91.4% | 60.3% |

On collections without a copied template (Chinese and Belgian statutes,
Brazilian case law, EU law) deboil gave no consistent gain, and forcing it on
made search worse. By default it checks for a template first and changes
nothing if there is none. See [When not to use deboil](when-not-to-use.md).

- No LLM calls, no GPU, the same result every time.
- Four dependencies: numpy, regex, PyYAML, Typer.
- Works in any language; Chinese is scored with character pairs.
