"""LangChain adapter: retriever, embeddings wrapper and document transformer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from deboil.embed import require, texts_for_embedding
from deboil.model import Deboil
from deboil.score import SoftBM25
from deboil.score.bm25 import LengthMode

try:
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.documents import BaseDocumentTransformer, Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.retrievers import BaseRetriever
    from pydantic import ConfigDict, PrivateAttr
except ImportError:  # pragma: no cover
    require("langchain-core", "langchain")

HARD_TEXT_KEY = "deboil_hard_text"
SHARE_KEY = "deboil_boilerplate_share"


class DeboilRetriever(BaseRetriever):
    """Soft BM25 over LangChain documents. Returns the original documents.

    Combine it with a dense retriever in ``EnsembleRetriever`` for hybrid search.
    Set ``document_key`` to the metadata field naming the source file (often
    ``"source"``) so whole documents are scored too.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: list[Document]
    model: Deboil
    k: int = 4
    weight: float = 0.2
    length: LengthMode = "plain"
    document_key: str | None = None
    document_weight: float = 2.0
    section_weight: float | None = None
    _index: SoftBM25 = PrivateAttr()

    def model_post_init(self, context: Any) -> None:
        texts = [document.page_content for document in self.documents]
        if not self.model.is_fitted:
            self.model.fit(texts)
        documents = (
            [str(document.metadata.get(self.document_key, "")) for document in self.documents]
            if self.document_key
            else None
        )
        self._index = SoftBM25(
            self.model,
            weight=self.weight,
            length=self.length,
            document_weight=self.document_weight,
            section_weight=self.section_weight,
        ).index(texts, documents=documents)

    @classmethod
    def from_documents(
        cls, documents: Sequence[Document], model: Deboil | None = None, **kwargs: Any
    ) -> DeboilRetriever:
        """Fit a model on the documents (unless one is given) and index them."""
        return cls(documents=list(documents), model=model or Deboil(), **kwargs)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        hits = self._index.search(query, self.k)
        return [self.documents[hit.position] for hit in hits]


class DeboilEmbeddings(Embeddings):
    """Wraps any LangChain embeddings: documents as hard text, queries unchanged.

    Experimental. For search, embed the original text and let deboil change only
    the BM25 side: with ``for_templates()`` hard-text embeddings lost 40% of
    recall@8 on LegalBench-RAG-mini. Hard text suits clustering better.
    """

    def __init__(self, inner: Embeddings, model: Deboil) -> None:
        self.inner = inner
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents(texts_for_embedding(self.model, texts))

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(text)


class DeboilTransformer(BaseDocumentTransformer):
    """Adds hard text and boilerplate share to each document's metadata.

    ``page_content`` stays the original text, so the LLM never sees hard text.
    """

    def __init__(self, model: Deboil) -> None:
        self.model = model

    def transform_documents(
        self, documents: Sequence[Document], **kwargs: Any
    ) -> Sequence[Document]:
        masks = self.model.transform([document.page_content for document in documents])
        return [
            Document(
                page_content=document.page_content,
                metadata={
                    **document.metadata,
                    HARD_TEXT_KEY: mask.hard_text(),
                    SHARE_KEY: mask.boilerplate_share,
                },
            )
            for document, mask in zip(documents, masks, strict=True)
        ]
