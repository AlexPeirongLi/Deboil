# Rule packs

A rule pack is a YAML file that tells deboil what must stay visible.

```yaml
name: my-contracts
version: 1
languages: [en]
description: References in our supplier contracts
protect:                       # never hidden
  - name: clause_ref
    pattern: '(?i)\bclause\s+\d+(?:\.\d+)*'
    examples: ["Clause 12.3", "clause 4"]
atomic:                        # hidden only as a whole unit
  - name: amount_usd
    pattern: '\$\d+(?:,\d{3})*(?:\.\d{2})?'
    examples: ["$1,000", "$25.50"]
split:                         # where a section starts (--split article)
  - name: clause_heading
    pattern: '(?m)^\d+\.\s'
allow:                         # phrases never hidden
  - force majeure
tests:
  should_match: ["see Clause 12.3"]      # found by a protect or atomic rule
  should_not_match: ["$1,000"]          # not found by any protect rule
```

Use it with `Deboil(protect=["generic", "my-contracts.yaml"])` or
`--protect generic --protect my-contracts.yaml`.

## Checks when a pack loads

- every pattern compiles and doesn't match the empty string;
- every example matches its pattern in full;
- `tests` pass;
- unknown keys are errors, which catches typos;
- a `protect` rule that matches an amount raises a warning: amounts belong in
  `atomic`.

Rules run on NFKC text, so patterns, examples and tests are NFKC-normalised when
they load. For example, the ordinal sign in "n.º" becomes "o".

## Built-in packs

| Pack | Contents |
| --- | --- |
| `generic` (default) | § references and ISO/IEC/EN/IEEE/ASTM/DIN/BS codes; dates, percentages and currency amounts as atomic |
| `zh-standards` | GB, GB/T, JGJ, SL, DL/T, NB/T codes; 第X条 clause numbers; 表/图 references |
| `zh-law` | 《law titles》; 第X条第X款第X项 references; 〔2020〕45号 document numbers; dates and durations as atomic |
| `pt-law` | Decreto-Lei, Lei, Portaria, Despacho numbers; artigo references; euro amounts |
| `eu-law` | Regulation (EU) 2016/679 and similar acts; Article 5(1)(a); OJ and CELEX references; dates and euro amounts |
| `en-contracts` | Section 12.3, Clause 4(b), Schedule 2, Exhibit A; "thirty (30) days" periods and dates |
| `finance` | IFRS, IAS, ASC, ASU standards; Form 10-K, Item 7A, Note 12; scaled and bracketed amounts, fiscal periods |

Load order: `generic`, then built-in packs, then your files.

New packs for other legal systems are very welcome: see CONTRIBUTING.md.
