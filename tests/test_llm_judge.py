import json

import pytest

from evaluation.llm_judge import LLMJudgeEvaluator


class MockLLMService:

    def __init__(self, response):
        self.response = response
        self.calls = 0

    def generate_response(self, prompt):
        self.calls += 1
        return self.response


def make_response(
    relevance=0.9,
    faithfulness=0.9,
    correctness=0.9,
    completeness=0.9,
    critical_unsupported_claims=None,
    reason="Evaluation completed."
):
    return json.dumps({
        "relevance": relevance,
        "faithfulness": faithfulness,
        "correctness": correctness,
        "completeness": completeness,
        "critical_unsupported_claims": (
            critical_unsupported_claims or []
        ),
        "reason": reason
    })


def test_supported_answer_passes():
    llm = MockLLMService(make_response())
    evaluator = LLMJudgeEvaluator(llm)

    result = evaluator.evaluate(
        question="When is my invoice due?",
        context="The invoice due date is January 15, 2027.",
        answer="Your invoice is due on January 15, 2027."
    )

    assert result["status"] == "PASS"
    assert result["overall_score"] == 0.9
    assert llm.calls == 1


def test_critical_unsupported_claim_fails():
    llm = MockLLMService(
        make_response(
            critical_unsupported_claims=[
                "Invented account suspension policy"
            ]
        )
    )
    evaluator = LLMJudgeEvaluator(llm)

    result = evaluator.evaluate(
        question="What happens if I pay late?",
        context="The account may receive a late payment fee.",
        answer="Your account will be suspended immediately."
    )

    assert result["status"] == "FAIL"


def test_low_scores_fail():
    llm = MockLLMService(
        make_response(
            relevance=0.4,
            faithfulness=0.4,
            correctness=0.4,
            completeness=0.4
        )
    )
    evaluator = LLMJudgeEvaluator(llm)

    result = evaluator.evaluate(
        question="When is my invoice due?",
        context="The invoice due date is January 15, 2027.",
        answer="Your invoice is due tomorrow."
    )

    assert result["status"] == "FAIL"


def test_intermediate_scores_are_uncertain():
    llm = MockLLMService(
        make_response(
            relevance=0.7,
            faithfulness=0.7,
            correctness=0.7,
            completeness=0.7
        )
    )
    evaluator = LLMJudgeEvaluator(llm)

    result = evaluator.evaluate(
        question="When is my invoice due?",
        context="The invoice due date is January 15, 2027.",
        answer="Your invoice is due in January."
    )

    assert result["status"] == "UNCERTAIN"


def test_invalid_json_raises_error():
    llm = MockLLMService("This is not JSON.")
    evaluator = LLMJudgeEvaluator(llm)

    with pytest.raises(ValueError, match="invalid JSON"):
        evaluator.evaluate(
            question="When is my invoice due?",
            context="Invoice due date: January 15, 2027.",
            answer="Your invoice is due on January 15, 2027."
        )


def test_out_of_range_score_raises_error():
    llm = MockLLMService(
        make_response(relevance=1.5)
    )
    evaluator = LLMJudgeEvaluator(llm)

    with pytest.raises(ValueError, match="Invalid score"):
        evaluator.evaluate(
            question="When is my invoice due?",
            context="Invoice due date: January 15, 2027.",
            answer="Your invoice is due on January 15, 2027."
        )


def test_empty_question_is_rejected():
    llm = MockLLMService(make_response())
    evaluator = LLMJudgeEvaluator(llm)

    with pytest.raises(ValueError, match="Question cannot be empty"):
        evaluator.evaluate(
            question="",
            context="Some context.",
            answer="Some answer."
        )

    assert llm.calls == 0
