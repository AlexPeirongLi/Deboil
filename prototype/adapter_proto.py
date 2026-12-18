from typing import Any, List
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.callbacks import CallbackManagerForRetrieverRun
import soft_modes as S

class DeboilRetriever(BaseRetriever):
    documents: List[Document]
    scorer: Any
    tokenize_query: Any
    k: int = 4
    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        scores = self.scorer.scores(self.tokenize_query(query))
        order = sorted(range(len(scores)), key=lambda index: -scores[index])[: self.k]
        return [self.documents[index] for index in order]

class DeboilEmbeddings(Embeddings):
    def __init__(self, inner, to_hard_text):
        self.inner = inner
        self.to_hard_text = to_hard_text
    def embed_documents(self, texts):
        return self.inner.embed_documents([self.to_hard_text(text) for text in texts])
    def embed_query(self, text):
        return self.inner.embed_query(text)

documents = [Document(page_content=text, metadata={"position": index}) for index, text in enumerate(S.C.sections)]
retriever = DeboilRetriever(documents=documents, scorer=S.SoftBM25(S.zhdocs, 0.2, "filtered"), tokenize_query=S.zhq, k=3)
for query in S.C.queries[:2]:
    print(query, "->", [document.metadata["position"] for document in retriever.invoke(query)])
