# Look-alike documents

Collections built from one template (NDAs, leases, supplier agreements) defeat
embeddings in a specific way: most chunks of one document read almost the same as
the chunks of every other document, so a vector search returns the right clause
from the wrong contract. Reuter et al. (2025) call this document-level retrieval
mismatch and measured it above 95% on ContractNLI. deboil has three tools for it.

## Route the question to a document

When you index with `documents=` (the file each chunk comes from),
`SoftBM25.search_documents` scores whole documents and returns the best ones. Use it to filter your
vector store, then let the embeddings rank the passages inside that document:

```python
from deboil import Deboil, SoftBM25

model = Deboil.for_templates().fit(chunks)
router = SoftBM25(model, section_weight=1.0).index(chunks, documents=file_names)

best = router.search_documents(question, k=1)[0].name
hits = vector_store.similarity_search(question, k=8, filter={"source": best})
```

Route only when each answer sits in one document. Filtering to the top three
documents instead of one did worse on ContractNLI (top-8 recall 0.375 against
0.628): once several look-alikes are allowed back in, the embeddings again mix
them up.

## Put document keys in front of each chunk

`document_keys` finds, for each document, the few phrases that no more than 5%
of the documents use (party names, places, products), and `with_keys` writes
them as a header in front of each chunk. Embed the keyed chunks; send the
original chunks to the LLM.

```python
from deboil import Deboil, document_keys, with_keys

keys = document_keys(Deboil().fit(chunks), chunks, file_names)
to_embed = with_keys(chunks, file_names, keys)              # "name; key; key\n\nchunk"
to_embed = with_keys(chunks, file_names, keys, names=False)  # keys only, for opaque names
```

This is a summary-free version of contextual chunk headers: no LLM call per
document, and the header holds exactly the words that tell documents apart.
`deboil keys PATH` prints the keys of every file.

## Results

BAAI/bge-small-en-v1.5 embeddings, 500-character chunks, protocol fixed in advance.

ContractNLI (95 NDAs, 3,307 chunks, 500 questions not used for tuning):

| System | Right document at rank 1 | Top-8 character recall | Top-8 chunks from a wrong document |
| --- | --- | --- | --- |
| Embeddings, original chunks | 0.188 | 0.062 | 93% |
| Embeddings, keys header | 0.410 | 0.279 | 71% |
| Embeddings, file name header | 0.698 | 0.478 | 44% |
| Embeddings, file name and keys header | 0.700 | 0.510 | 42% |
| deboil routes, embeddings rank inside the document | **0.926** | **0.628** | **7%** |

All differences to the first row: p < 0.001. ContractNLI file names often hold the
party names, which is why the name header does so well; real collections with
numbered or hashed file names get only the keys.

CUAD (a seeded sample of 100 contracts, 18,349 chunks, 110 questions) is not one
template, and the embeddings already find the right contract (0.991). The keys
still help them find the passage inside it:

| System | Top-8 character recall | Top-8 chunks from a wrong document |
| --- | --- | --- |
| Embeddings, original chunks | 0.182 | 21% |
| Embeddings, keys header | 0.368 (p < 0.001) | 9% |
| Embeddings, file name and keys header | 0.446 (p < 0.001) | 3% |
| deboil routes, embeddings rank inside the document | 0.246 (p = 0.004) | 0% |

LegalBench-RAG-mini (72 documents from all four subsets: NDAs, merger agreements,
commercial contracts, privacy policies; 34,180 chunks, 776 questions):

| System | Right document at rank 1 | Top-8 character recall |
| --- | --- | --- |
| Embeddings, original chunks | 0.769 | 0.152 |
| Embeddings, keys header | 0.826 | 0.281 |
| Embeddings, file name and keys header | **0.957** | **0.403** |
| deboil routes, embeddings rank inside the document | 0.927 | 0.311 |
| deboil routes, keyed embeddings rank inside it (exploratory) | 0.927 | 0.362 |

All p < 0.001 against the first row.

Which to use: the file name and keys header is the simplest gain and never hurt
in these tests. Routing gives the most on collections from one template
(ContractNLI) and still works when file names say nothing: without the name
fallback it reached 0.768 right document and 0.521 recall on ContractNLI
(exploratory). Routing needs each answer to sit in one document.

Routing and keys combine well: route with deboil, then rank the chunks of that
document by their keyed embeddings. Tried after the fixed protocol, so treat it as
exploratory: ContractNLI top-8 recall 0.654 (routing alone 0.628), CUAD 0.386
(keys alone 0.368), LegalBench-RAG-mini 0.362 (routing alone 0.311).

## See what each document changes

`deboil diff` lists, per file, the passages that are not template wording (what
was filled in or rewritten) and the template phrases that most files contain but
this one lacks (a deleted or reworded standard clause):

```bash
deboil diff contracts/ --templates --split heading --document acme-nda.docx
deboil diff contracts/ --templates --format json > differences.json
```

```python
from deboil import Deboil
from deboil.differences import template_differences

model = Deboil.for_templates().fit(sections)
for result in template_differences(model, sections, file_names):
    print(result.document, result.missing, [passage.text for passage in result.added])
```

It is a review aid, not a redline: it shows where to look. To check a new
contract against your standard, put it in the folder with the others.

## PDF and Word files

```bash
pip install "deboil[pdf,docx]"
deboil diff contracts/ --templates --split heading
```

Folders may hold `.pdf` and `.docx` files next to `.txt` and `.md`. PDF pages are
joined with blank lines (`--split paragraph` keeps them apart); Word headings
become Markdown headings, so `--split heading` follows the document's own
structure. Scanned PDFs without a text layer need OCR first.
