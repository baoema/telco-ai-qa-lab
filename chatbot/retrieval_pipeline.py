from chatbot.knowledge_base import KnowledgeBase
from chatbot.chunker import DocumentChunker
from chatbot.retriever import Retriever


class RetrievalPipeline:

    def __init__(self):
        self.knowledge_base = KnowledgeBase()
        self.chunker = DocumentChunker()

    def retrieve_context(self, query: str, top_k: int = 2) -> list[str]:
        document = self.knowledge_base.load_billing_information()

        chunks = self.chunker.split_document(document)

        retriever = Retriever(chunks)

        return retriever.retrieve(query, top_k)