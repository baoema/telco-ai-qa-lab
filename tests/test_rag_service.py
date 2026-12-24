from unittest.mock import Mock, patch

import pytest

from chatbot.rag_service import RAGService


@pytest.fixture
def rag_service():
    with patch("chatbot.rag_service.LLMService"):
        service = RAGService()

    service.retrieval_pipeline = Mock()
    service.llm_service = Mock()

    return service


def test_rag_generates_answer_using_retrieved_context(rag_service):
    context = [
        "The invoice due date for customer accounts is January 15, 2027."
    ]

    rag_service.retrieval_pipeline.retrieve_context.return_value = context
    rag_service.llm_service.generate_response.return_value = (
        "Your invoice is due on January 15, 2027."
    )

    result = rag_service.generate_answer("When is my invoice due?")

    assert result["has_context"] is True
    assert result["context"] == context
    assert "January 15, 2027" in result["answer"]

    rag_service.llm_service.generate_response.assert_called_once()


def test_rag_does_not_call_llm_without_context(rag_service):
    rag_service.retrieval_pipeline.retrieve_context.return_value = []

    result = rag_service.generate_answer(
        "What is the monthly price of the premium plan?"
    )

    assert result["has_context"] is False
    assert result["context"] == []
    assert "not enough information" in result["answer"].lower()

    rag_service.llm_service.generate_response.assert_not_called()


def test_rag_handles_insufficient_context(rag_service):
    context = [
        "The account may receive a late payment fee."
    ]

    rag_service.retrieval_pipeline.retrieve_context.return_value = context
    rag_service.llm_service.generate_response.return_value = (
        "I do not have enough information to provide the exact fee."
    )

    result = rag_service.generate_answer(
        "How much exactly is the late payment fee?"
    )

    assert result["has_context"] is True
    assert "exact fee" in result["answer"].lower()

    rag_service.llm_service.generate_response.assert_called_once()


def test_rag_rejects_empty_question(rag_service):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_service.generate_answer("")

    rag_service.retrieval_pipeline.retrieve_context.assert_not_called()
    rag_service.llm_service.generate_response.assert_not_called()


def test_rag_rejects_whitespace_question(rag_service):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_service.generate_answer("   ")

    rag_service.retrieval_pipeline.retrieve_context.assert_not_called()
    rag_service.llm_service.generate_response.assert_not_called()
