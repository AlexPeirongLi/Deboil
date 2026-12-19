# LangChain and LlamaIndex

deboil changes the keyword (BM25) side of a pipeline. Embed the original documents:
hard text made dense retrieval clearly worse in our tests (with `for_templates()` on
LegalBench-RAG-mini, recall@8 0.164 → 0.098 with bge-small, and the hybrid lost 10
points of recall@64). Deboil BM25 plus embeddings of the original text was the best
hybrid there (right document first 0.813 → 0.870). The LLM always gets the original text.

## LangChain

```bash
pip install "deboil[langchain]"
```

```python
from langchain.retrievers import EnsembleRetriever
from deboil.adapters.langchain import DeboilRetriever, DeboilTransformer

keyword = DeboilRetriever.from_documents(documents, k=8)
dense = YourVectorStore.from_documents(documents, your_embeddings).as_retriever()
hybrid = EnsembleRetriever(retrievers=[keyword, dense])
```

`DeboilEmbeddings(your_embeddings, keyword.model)` embeds documents as hard text.
It is kept for experiments; it is not recommended for search.

`DeboilTransformer(model)` adds `deboil_hard_text` and
`deboil_boilerplate_share` to each document's metadata.

## LlamaIndex

```bash
pip install "deboil[llamaindex]"
```

```python
from deboil.adapters.llamaindex import DeboilEmbedding, DeboilNodeTransform, DeboilRetriever

retriever = DeboilRetriever(nodes, similarity_top_k=8)
```

`DeboilEmbedding(inner=..., deboil_model=...)` embeds hard text; as with LangChain,
it is not recommended for search.

`DeboilNodeTransform(deboil_model=model)` adds the same metadata and keeps it
out of the text sent to the LLM and the embedder.

## Your own pipeline

```python
from deboil import hard_text, reciprocal_rank_fusion, similarity_matrix

texts_without_boilerplate = hard_text(model, sections)
fused = reciprocal_rank_fusion([bm25_ids, dense_ids])
matrix = similarity_matrix(model, sections, method=your_embed_function)
```
