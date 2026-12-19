import asyncio

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import MetadataMode, NodeRelationship, RelatedNodeInfo, TextNode

from deboil import Deboil
from deboil.adapters.llamaindex import (
    DeboilEmbedding,
    DeboilNodeTransform,
    DeboilRetriever,
)
from tests.data import toy_chinese

SEEN: list[str] = []


class RecordingEmbedding(MockEmbedding):
    def _get_text_embedding(self, text):
        SEEN.append(text)
        return super()._get_text_embedding(text)


def make_nodes():
    return [
        TextNode(text=text, id_=f"node-{number}")
        for number, text in enumerate(toy_chinese.sections)
    ]


def test_retriever_finds_the_right_penalty():
    retriever = DeboilRetriever(make_nodes(), Deboil(), similarity_top_k=2, length="content")
    for target, query in enumerate(toy_chinese.queries):
        results = retriever.retrieve(query)
        assert len(results) == 2
        assert results[0].node.node_id == f"node-{target}"
        assert results[0].score > results[1].score


def test_retriever_accepts_a_fitted_model(chinese_model):
    retriever = DeboilRetriever(
        make_nodes(), model=chinese_model, similarity_top_k=1, length="content"
    )
    assert retriever.retrieve(toy_chinese.queries[3])[0].node.node_id == "node-3"


def test_embedding_uses_hard_text_for_documents_only(chinese_model):
    inner = RecordingEmbedding(embed_dim=4)
    SEEN.clear()
    embedding = DeboilEmbedding(inner=inner, deboil_model=chinese_model)
    embedding.get_text_embedding(toy_chinese.sections[0])
    embedding.get_text_embedding_batch(toy_chinese.sections[1:2])
    asyncio.run(embedding.aget_text_embedding(toy_chinese.sections[2]))
    vector = embedding.get_query_embedding(toy_chinese.penalty_sentence)
    asyncio.run(embedding.aget_query_embedding("query"))
    assert set(SEEN) == {
        "施工单位未按规定设置安全防护设施。",
        "监理单位未对混凝土强度进行抽检。",
    }
    assert len(vector) == 4


def test_node_transform_hides_hard_text_from_llm_and_embedder(chinese_model):
    nodes = DeboilNodeTransform(deboil_model=chinese_model)(make_nodes()[:1])
    node = nodes[0]
    assert node.metadata["deboil_hard_text"] == "施工单位未按规定设置安全防护设施。"
    assert "deboil_hard_text" not in node.get_content(metadata_mode=MetadataMode.LLM)
    assert "deboil_hard_text" not in node.get_content(metadata_mode=MetadataMode.EMBED)
    assert node.get_content(metadata_mode=MetadataMode.NONE) == toy_chinese.sections[0]
    DeboilNodeTransform(deboil_model=chinese_model)(nodes)
    assert node.excluded_llm_metadata_keys.count("deboil_hard_text") == 1


def test_retriever_scores_whole_documents_by_source():
    from tests.test_bm25 import template_contracts

    sections, names = template_contracts()
    nodes = [
        TextNode(
            text=text,
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=name)},
        )
        for text, name in zip(sections, names, strict=True)
    ]
    query = "how many days written notice to end the Dunmore agreement"
    model = Deboil(min_prominence=None)
    grouped = DeboilRetriever(nodes, model, similarity_top_k=1, weight=1.0, score_documents=True)
    assert grouped.retrieve(query)[0].node.ref_doc_id == "Dunmore"
    ungrouped = DeboilRetriever(nodes, model, similarity_top_k=1, weight=1.0)
    assert ungrouped.retrieve(query)[0].node.ref_doc_id == "Acme"
