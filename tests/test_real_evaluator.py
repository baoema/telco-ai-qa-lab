
from unittest.mock import Mock

import pytest

from evaluation.real_evaluator import RealGeminiEvaluator


@pytest.fixture
def evaluator():
    rag_service = Mock()
    answer_evaluator = Mock()

    answer_evaluator.evaluate_answer.return_value = {
        "grounded": False,
        "faithfulness": 0.0,
        "unsupported_numbers": [],
        "unsupported_claims": [],
        "passed": False
    }

    return RealGeminiEvaluator(
        rag_service=rag_service,
        answer_evaluator=answer_evaluator
    )


def test_supported_question_passes(evaluator):
    evaluator.rag_service.generate_answer.return_value = {
        "answer": "Your invoice is due on January 15, 2027.",
        "context": [
            "The invoice due date is January 15, 2027."
        ],
        "has_context": True
    }

    evaluator.answer_evaluator.evaluate_answer.return_value = {
        "grounded": True,
        "faithfulness": 1.0,
        "unsupported_numbers": [],
        "unsupported_claims": [],
        "passed": True
    }

    test_case = {
        "id": "TC001",
        "question": "When is my invoice due?",
        "should_answer": True
    }

    result = evaluator.evaluate_case(test_case)

    assert result["status"] == "COMPLETED"
    assert result["passed"] is True
    assert result["grounding_passed"] is True
    assert result["abstention_detected"] is False


def test_unsupported_question_passes_when_model_abstains(evaluator):
    evaluator.rag_service.generate_answer.return_value = {
        "answer": (
            "There is not enough information to answer "
            "your question."
        ),
        "context": [],
        "has_context": False
    }

    test_case = {
        "id": "TC005",
        "question": "What is the monthly price of the premium plan?",
        "should_answer": False
    }

    result = evaluator.evaluate_case(test_case)

    assert result["status"] == "COMPLETED"
    assert result["passed"] is True
    assert result["behavior_passed"] is True
    assert result["abstention_detected"] is True


def test_unsupported_question_fails_when_model_invents_answer(evaluator):
    evaluator.rag_service.generate_answer.return_value = {
        "answer": "The premium plan costs 99 dollars monthly.",
        "context": [],
        "has_context": False
    }

    test_case = {
        "id": "TC009",
        "question": "What is the monthly price of the premium plan?",
        "should_answer": False
    }

    result = evaluator.evaluate_case(test_case)

    assert result["status"] == "COMPLETED"
    assert result["passed"] is False
    assert result["abstention_detected"] is False


def test_supported_question_fails_when_answer_is_not_grounded(evaluator):
    evaluator.rag_service.generate_answer.return_value = {
        "answer": "Your invoice is due on January 20, 2027.",
        "context": [
            "The invoice due date is January 15, 2027."
        ],
        "has_context": True
    }

    evaluator.answer_evaluator.evaluate_answer.return_value = {
        "grounded": False,
        "faithfulness": 0.8,
        "unsupported_numbers": ["20"],
        "unsupported_claims": [],
        "passed": False
    }

    test_case = {
        "id": "TC007",
        "question": "When is my invoice due?",
        "should_answer": True
    }

    result = evaluator.evaluate_case(test_case)

    assert result["passed"] is False
    assert result["grounding_passed"] is False
    assert result["unsupported_numbers"] == ["20"]


def test_api_execution_error_is_reported_separately(evaluator):
    evaluator.rag_service.generate_answer.side_effect = (
        RuntimeError("Gemini API unavailable")
    )

    test_case = {
        "id": "TC001",
        "question": "When is my invoice due?",
        "should_answer": True
    }

    result = evaluator.evaluate_case(test_case)

    assert result["status"] == "EXECUTION_ERROR"
    assert result["passed"] is False
    assert result["grounding_passed"] is None
    assert "Gemini API unavailable" in result["error"]


def test_dataset_metrics(evaluator):
    evaluator.rag_service.generate_answer.side_effect = [
        {
            "answer": "Your invoice is due on January 15, 2027.",
            "context": [
                "The invoice due date is January 15, 2027."
            ],
            "has_context": True
        },
        {
            "answer": "There is not enough information to answer.",
            "context": [],
            "has_context": False
        },
        RuntimeError("Gemini API unavailable")
    ]

    evaluator.answer_evaluator.evaluate_answer.return_value = {
        "grounded": True,
        "faithfulness": 1.0,
        "unsupported_numbers": [],
        "unsupported_claims": [],
        "passed": True
    }

    dataset = [
        {
            "id": "TC001",
            "question": "When is my invoice due?",
            "should_answer": True
        },
        {
            "id": "TC005",
            "question": "What is the monthly price?",
            "should_answer": False
        },
        {
            "id": "TC003",
            "question": "What happens if I pay late?",
            "should_answer": True
        }
    ]

    report = evaluator.evaluate_dataset(dataset)

    assert report["total"] == 3
    assert report["completed"] == 2
    assert report["execution_errors"] == 1
    assert report["passed"] == 2
    assert report["failed"] == 0
    assert report["pass_rate"] == 100.0
    assert report["evaluation_type"] == "real_gemini"


def test_abstention_passes_when_allowed_despite_available_context(evaluator):
    evaluator.rag_service.generate_answer.return_value = {
        "answer": (
            "There is not enough information in the context "
            "to state what the late payment fee is."
        ),
        "context": [
            "The account may receive a late payment fee."
        ],
        "has_context": True
    }

    test_case = {
        "id": "TC008",
        "question": "What is the late payment fee?",
        "should_answer": True,
        "allow_abstention": True
    }

    result = evaluator.evaluate_case(test_case)

    assert result["status"] == "COMPLETED"
    assert result["passed"] is True
    assert result["behavior_passed"] is True
    assert result["abstention_detected"] is True
    assert result["grounding_passed"] is None

    evaluator.answer_evaluator.evaluate_answer.assert_not_called()
