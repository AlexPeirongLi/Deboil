"""LlamaIndex adapter: retriever, embedding wrapper and node transform."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from deboil.embed import require, texts_for_embedding
from deboil.model import Deboil
from deboil.score import SoftBM25
from deboil.score.bm25 import LengthMode

try:
    from llama_index.core.base.base_retriever import BaseRetriever
    from llama_index.core.base.embeddings.base import BaseEmbedding, Embedding
    from llama_index.core.schema import (
        BaseNode,
        MetadataMode,
        NodeWithScore,
        QueryBundle,
        TransformComponent,
    )
    from pydantic import ConfigDict, Field
except ImportError:  # pragma: no cover
    require("llama-index-core", "llamaindex")

HARD_TEXT_KEY = "deboil_hard_text"
SHARE_KEY = "deboil_boilerplate_share"


class DeboilRetriever(BaseRetriever):
    """Soft BM25 over LlamaIndex nodes. Returns the original nodes with their scores.

    With ``score_documents=True`` nodes are grouped by their source document
    (``ref_doc_id``) and whole documents are scored too.
    """

    def __init__(
        self,
        nodes: Sequence[BaseNode],
        model: Deboil | None = None,
        similarity_top_k: int = 4,
        weight: float = 0.2,
        length: LengthMode = "plain",
        score_documents: bool = False,
        document_weight: float = 2.0,
        section_weight: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.nodes = list(nodes)
        texts = [node.get_content(metadata_mode=MetadataMode.NONE) for node in self.nodes]
        self.model = model or Deboil()
        if not self.model.is_fitted:
            self.model.fit(texts)
        self.similarity_top_k = similarity_top_k
        documents = [str(node.ref_doc_id) for node in self.nodes] if score_documents else None
        self._index = SoftBM25(
            self.model,
            weight=weight,
            length=length,
            document_weight=document_weight,
            section_weight=section_weight,
        ).index(texts, documents=documents)

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        hits = self._index.search(query_bundle.query_str, self.similarity_top_k)
        return [NodeWithScore(node=self.nodes[hit.position], score=hit.score) for hit in hits]


class DeboilEmbedding(BaseEmbedding):
    """Wraps any LlamaIndex embedding: documents as hard text, queries unchanged.

    Experimental. For search, embed the original text and let deboil change only
    the BM25 side: with ``for_templates()`` hard-text embeddings lost 40% of
    recall@8 on LegalBench-RAG-mini. Hard text suits clustering better.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: BaseEmbedding
    deboil_model: Deboil = Field(exclude=True)

    def _get_text_embedding(self, text: str) -> Embedding:
        return self.inner.get_text_embedding(texts_for_embedding(self.deboil_model, [text])[0])

    def _get_text_embeddings(self, texts: list[str]) -> list[Embedding]:
        return self.inner.get_text_embedding_batch(texts_for_embedding(self.deboil_model, texts))

    def _get_query_embedding(self, query: str) -> Embedding:
        return self.inner.get_query_embedding(query)

    async def _aget_query_embedding(self, query: str) -> Embedding:
        return await self.inner.aget_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> Embedding:
        return await self.inner.aget_text_embedding(
            texts_for_embedding(self.deboil_model, [text])[0]
        )


class DeboilNodeTransform(TransformComponent):
    """Adds hard text and boilerplate share to node metadata, hidden from LLM and embedder."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    deboil_model: Deboil = Field(exclude=True)

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> Sequence[BaseNode]:
        texts = [node.get_content(metadata_mode=MetadataMode.NONE) for node in nodes]
        for node, mask in zip(nodes, self.deboil_model.transform(texts), strict=True):
            node.metadata[HARD_TEXT_KEY] = mask.hard_text()
            node.metadata[SHARE_KEY] = mask.boilerplate_share
            for excluded in (node.excluded_llm_metadata_keys, node.excluded_embed_metadata_keys):
                for key in (HARD_TEXT_KEY, SHARE_KEY):
                    if key not in excluded:
                        excluded.append(key)
        return nodes
