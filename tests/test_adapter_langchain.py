import pytest

pytest.importorskip("langchain_core")

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from deboil import Deboil
from deboil.adapters.langchain import (
    DeboilEmbeddings,
    DeboilRetriever,
    DeboilTransformer,
)
from tests.data import toy_chinese


class RecordingEmbeddings(Embeddings):
    def __init__(self):
        self.documents = []
        self.queries = []

    def embed_documents(self, texts):
        self.documents.extend(texts)
        return [[float(len(text))] for text in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return [float(len(text))]


@pytest.fixture(scope="module")
def documents():
    return [
        Document(page_content=text, metadata={"position": number})
        for number, text in enumerate(toy_chinese.sections)
    ]


def test_retriever_finds_the_right_penalty(documents):
    retriever = DeboilRetriever.from_documents(documents, Deboil(), k=3, length="content")
    for target, query in enumerate(toy_chinese.queries):
        found = retriever.invoke(query)
        assert len(found) == 3
        assert found[0].metadata["position"] == target
        assert found[0].page_content == toy_chinese.sections[target]


def test_retriever_reuses_a_fitted_model(documents, chinese_model):
    retriever = DeboilRetriever(documents=documents, model=chinese_model, k=1, length="content")
    assert retriever.model is chinese_model
    assert retriever.invoke(toy_chinese.queries[0])[0].metadata["position"] == 0


def test_embeddings_use_hard_text_for_documents_only(chinese_model):
    inner = RecordingEmbeddings()
    embeddings = DeboilEmbeddings(inner, chinese_model)
    embeddings.embed_documents([toy_chinese.sections[0], toy_chinese.penalty_sentence])
    embeddings.embed_query(toy_chinese.penalty_sentence)
    assert inner.documents == ["施工单位未按规定设置安全防护设施。", toy_chinese.penalty_sentence]
    assert inner.queries == [toy_chinese.penalty_sentence]


def test_transformer_adds_metadata_and_keeps_content(documents, chinese_model):
    transformed = DeboilTransformer(chinese_model).transform_documents(documents[:1])
    document = transformed[0]
    assert document.page_content == toy_chinese.sections[0]
    assert document.metadata["position"] == 0
    assert document.metadata["deboil_hard_text"] == "施工单位未按规定设置安全防护设施。"
    assert document.metadata["deboil_boilerplate_share"] > 0.5


def test_default_model_is_fitted_on_the_documents(documents):
    retriever = DeboilRetriever(documents=documents, model=Deboil(), length="content")
    assert retriever.model.threshold == 8


def test_retriever_scores_whole_documents_by_metadata_key():
    from tests.test_bm25 import template_contracts

    sections, names = template_contracts()
    documents = [
        Document(page_content=text, metadata={"source": name})
        for text, name in zip(sections, names, strict=True)
    ]
    query = "how many days written notice to end the Dunmore agreement"
    model = Deboil(min_prominence=None)
    grouped = DeboilRetriever.from_documents(
        documents, model, k=1, weight=1.0, document_key="source"
    )
    assert grouped.invoke(query)[0].metadata["source"] == "Dunmore"
    ungrouped = DeboilRetriever.from_documents(documents, model, k=1, weight=1.0)
    assert ungrouped.invoke(query)[0].metadata["source"] == "Acme"
