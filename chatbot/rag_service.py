
from chatbot.llm_service import LLMService
from chatbot.retrieval_pipeline import RetrievalPipeline


class RAGService:
    """
    Combines document retrieval with Gemini to generate
    context-grounded answers.
    """

    SYSTEM_INSTRUCTIONS = """
You are a telecommunications customer support assistant.

Answer the user's question using ONLY the information
provided in the context.

Rules:
- Do not invent dates, prices, fees, policies or services.
- Do not use external knowledge.
- If the context does not contain the answer, clearly say
  that there is not enough information.
- Do not make assumptions.
- Respond in the same language as the user.
- Keep answers clear and concise.
"""

    def __init__(self):
        self.retrieval_pipeline = RetrievalPipeline()
        self.llm_service = LLMService()

    def generate_answer(self, question: str, top_k: int = 2) -> dict:
        """
        Retrieves relevant context and generates a grounded answer.
        """

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        context_chunks = self.retrieval_pipeline.retrieve_context(
            question,
            top_k=top_k
        )

        if not context_chunks:
            return {
                "question": question,
                "context": [],
                "answer": (
                    "There is not enough information to "
                    "answer your question."
                ),
                "has_context": False
            }

        context = "\n\n".join(context_chunks)

        prompt = f"""
{self.SYSTEM_INSTRUCTIONS}

CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

        answer = self.llm_service.generate_response(prompt)

        return {
            "question": question,
            "context": context_chunks,
            "answer": answer,
            "has_context": True
        }
