import pytest
from unittest.mock import MagicMock

from chatbot.llm_service import LLMService


def test_init_without_api_key(monkeypatch):
    monkeypatch.setattr(
        "chatbot.llm_service.load_dotenv",
        lambda **kwargs: None
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        LLMService()


def test_init_with_api_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-api-key")
    mock_client = MagicMock()

    monkeypatch.setattr(
        "chatbot.llm_service.genai.Client",
        lambda **kwargs: mock_client
    )

    service = LLMService(model="test-model")

    assert service.model == "test-model"
    assert service.client == mock_client


def test_generate_response_with_valid_prompt():
    service = LLMService.__new__(LLMService)
    service.model = "test-model"
    service.client = MagicMock()

    service.client.models.generate_content.return_value.text = (
        "  Hello from Gemini!  "
    )

    result = service.generate_response("  Hello  ")

    assert result == "Hello from Gemini!"

    service.client.models.generate_content.assert_called_once_with(
        model="test-model",
        contents="Hello"
    )


@pytest.mark.parametrize("prompt", ["", " ", "   "])
def test_generate_response_with_empty_prompt(prompt):
    service = LLMService.__new__(LLMService)

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        service.generate_response(prompt)


def test_generate_response_with_empty_api_response():
    service = LLMService.__new__(LLMService)
    service.model = "test-model"
    service.client = MagicMock()
    service.client.models.generate_content.return_value.text = ""

    with pytest.raises(RuntimeError, match="empty response"):
        service.generate_response("Hello")


def test_generate_response_with_api_error():
    service = LLMService.__new__(LLMService)
    service.model = "test-model"
    service.client = MagicMock()
    service.client.models.generate_content.side_effect = Exception(
        "API unavailable"
    )

    with pytest.raises(RuntimeError, match="API request failed"):
        service.generate_response("Hello")
