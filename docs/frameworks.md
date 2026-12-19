# LangChain and LlamaIndex

Documents are embedded as hard text and questions unchanged. The LLM always gets
the original text.

## LangChain

```bash
pip install "deboil[langchain]"
```

```python
from langchain.retrievers import EnsembleRetriever
from deboil.adapters.langchain import DeboilEmbeddings, DeboilRetriever, DeboilTransformer

keyword = DeboilRetriever.from_documents(documents, k=8)
embeddings = DeboilEmbeddings(your_embeddings, keyword.model)
dense = YourVectorStore.from_documents(documents, embeddings).as_retriever()
hybrid = EnsembleRetriever(retrievers=[keyword, dense])
```

`DeboilTransformer(model)` adds `deboil_hard_text` and
`deboil_boilerplate_share` to each document's metadata.

## LlamaIndex

```bash
pip install "deboil[llamaindex]"
```

```python
from deboil.adapters.llamaindex import DeboilEmbedding, DeboilNodeTransform, DeboilRetriever

retriever = DeboilRetriever(nodes, similarity_top_k=8)
embed_model = DeboilEmbedding(inner=your_embed_model, deboil_model=retriever.model)
```

`DeboilNodeTransform(deboil_model=model)` adds the same metadata and keeps it
out of the text sent to the LLM and the embedder.

## Your own pipeline

```python
from deboil import hard_text, reciprocal_rank_fusion, similarity_matrix

texts_to_embed = hard_text(model, sections)
fused = reciprocal_rank_fusion([bm25_ids, dense_ids])
matrix = similarity_matrix(model, sections, method=your_embed_function)
```
