# deboil

[中文](https://github.com/AlexPeirongLi/deboil/blob/main/README.zh.md) · [Português](https://github.com/AlexPeirongLi/deboil/blob/main/README.pt.md)

Collections built from copied templates (contracts from one model agreement,
leases, policies, standard forms) make keyword search and clustering treat
unrelated sections as near-duplicates. deboil finds the copied template wording
and turns it down in BM25 scoring, or removes it for clustering and embeddings.
Your LLM still gets the original text.

deboil is for heavily templated collections. It first checks that a collection
really contains a copied template; if it doesn't (most legislation, for example,
repeats in a smooth spread of common phrases), deboil changes nothing and search
works like plain BM25. On public legal benchmarks without copied templates
(STARD, LegalBench-RAG, JurisTCU) it gave no consistent gain, and forcing it on
there made search worse.

When you know your documents share a template (NDAs from one model agreement,
leases, standard forms), use `Deboil.for_templates()` or `--templates`. It always
treats the most common repeat as boilerplate, which helps pick the **right
document** among many that look alike: on 95 ContractNLI NDAs the right document
came first for 64.6% of questions, against 32.0% with plain BM25. It does not help
find the right passage inside a document, and on collections without a shared
template it can make search worse.

Tell the index which document each section comes from and it also scores whole
documents, then ranks the sections of the best-matching document first. The few
words that tell look-alike documents apart (party names, addresses, products)
are spread over many sections, so a single section rarely carries enough of
them. On the same 500 fresh ContractNLI questions this lifted the right document
at rank 1 to 77.4% with `for_templates()` (68.0% without it), and character
recall of the top 8 sections from 8.8% to 44.8%. On CUAD it doubled top-8 recall
(4.3% to 9.4%) without templates. Use it only when each answer sits in one
document: on STARD, where answers come from several laws, grouping articles by law
cut recall@100 from 0.651 to 0.587. So it is opt-in: `documents=` in Python, on by
default with `--templates` in the CLI (`--document-weight` to change it).
There the template is turned down only to choose the document, and passages
inside it are ranked on their full wording (`section_weight=1.0` in Python):
ContractNLI top-8 recall rises to 50.3% (right document 76.2%), CUAD to 9.6%.

Document names help as a fallback: a question word found in no section but in
exactly one file name ("the NDA between DoiT and ICN" and
`DoiT-ICN-NonDisclosure-Agreement.txt`) points to that document. On ContractNLI,
where many NDAs never name their parties in the text, this took the right
document at rank 1 to 91.4% and top-8 recall to 60.3%. It never fired on CUAD or
MAUD, whose company names are in the text. It reads file names as text, so turn
it off with `match_document_names=False` when names are hashes, numbers or misleading.

For embeddings over look-alike documents, deboil can pick the document and let
the vector store rank passages inside it (`search_documents`), or write each
document's distinctive phrases in front of its chunks before embedding
(`document_keys`, `with_keys`). On ContractNLI with bge-small embeddings, routing
lifted the right document at rank 1 from 18.8% to 92.6% and top-8 recall from
6.2% to 62.8%; on CUAD and LegalBench-RAG-mini the keys header doubled top-8
recall (0.182 to 0.368, 0.152 to 0.281). `deboil diff` shows what each contract adds to the shared template
and which standard phrases it lacks. See
[Look-alike documents](https://alexpeirongli.github.io/deboil/look-alike-documents/).

Status: early development. Documentation: <https://alexpeirongli.github.io/deboil/>

## Install

```bash
pip install -e ".[dev]"   # from a clone, until the first release
```

## Python

```python
from deboil import Deboil, SoftBM25

model = Deboil().fit(sections)                 # learn the boilerplate once
# model = Deboil.for_templates().fit(sections) # documents built from one template
hits = SoftBM25(model).index(sections, documents=file_names).search("question", k=8)
masks = model.transform(sections)              # one Mask per section
clean = [mask.hard_text() for mask in masks]   # for clustering and embeddings only
```

## Command line

```bash
deboil scan examples/leases --split heading   # what repeats, and where
deboil search examples/leases "what happens if the tenant keeps a pet without permission" --split heading --compare
deboil fit corpus/ --model corpus.deboil                  # save the model
deboil clean corpus/ --model corpus.deboil --out clean.jsonl
deboil scan corpus/ --fail-above 0.4                      # exit code 3 in CI if too much boilerplate
deboil scan corpus/ --format html --out report.html       # one offline HTML page
deboil diff contracts/ --templates --split heading        # what each contract changes
deboil keys contracts/                                    # distinctive phrases per file
```

`examples/leases` holds 28 made-up rental agreements (308 sections) whose clauses
share one long breach paragraph. Plain BM25 answers the pet question with breach
paragraphs; deboil returns the pet clauses. `scripts/make_leases.py` regenerates them.

Input is a folder of `.txt`/`.md`/`.pdf`/`.docx` files (PDF and Word need
`pip install "deboil[pdf,docx]"`), a `.jsonl` file (`--text-field`) or a `.csv`
file (`--column`). `--split paragraph | heading | article | regex:PATTERN` cuts
documents into sections; `article` uses the rule packs' patterns (第X条, Artigo X.º).

## LangChain and LlamaIndex

```python
from deboil.adapters.langchain import DeboilEmbeddings, DeboilRetriever   # pip install "deboil[langchain]"

retriever = DeboilRetriever.from_documents(documents, k=8)  # soft BM25, returns original documents
embeddings = DeboilEmbeddings(OpenAIEmbeddings(), retriever.model)  # documents as hard text
```

`deboil.adapters.llamaindex` has `DeboilRetriever`, `DeboilEmbedding` and
`DeboilNodeTransform` (`pip install "deboil[llamaindex]"`). Questions are embedded
unchanged, and the LLM always gets the original text.

## Rule packs

Rule packs are YAML files that say what must never be hidden (`protect`: standard
codes, article references), what is hidden only as a whole (`atomic`: amounts,
dates), where sections start (`split`), and phrases to keep (`allow`). Built-in packs:
`generic` (the default), `zh-standards`, `zh-law`, `pt-law`, `eu-law`,
`en-contracts` and `finance`. Run `deboil packs` to list them,
or pass your own file with `--protect my-pack.yaml`.

## License

Apache License 2.0. See [LICENSE](https://github.com/AlexPeirongLi/deboil/blob/main/LICENSE).
Contributions are welcome: see [CONTRIBUTING.md](https://github.com/AlexPeirongLi/deboil/blob/main/CONTRIBUTING.md).
