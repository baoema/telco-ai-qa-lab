from evaluation.cascade_evaluator import CascadeEvaluator


class MockHeuristicEvaluator:

    def __init__(self, result):
        self.result = result

    def evaluate_answer(self, answer, context):
        return self.result


class MockLLMJudge:

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = 0

    def evaluate(self, question, context, answer):
        self.calls += 1

        if self.error:
            raise self.error

        return self.result


def make_heuristic_result(
    status="UNCERTAIN",
    has_answer=True,
    numbers_supported=True,
    unsupported_claims=None
):
    return {
        "status": status,
        "has_answer": has_answer,
        "grounded": False,
        "faithfulness": 0.4,
        "numbers_supported": numbers_supported,
        "unsupported_numbers": [],
        "unsupported_claims": unsupported_claims or [],
        "passed": False
    }


def make_judge_result(status="PASS"):
    return {
        "relevance": 0.9,
        "faithfulness": 0.9,
        "correctness": 0.9,
        "completeness": 0.9,
        "overall_score": 0.9,
        "critical_unsupported_claims": [],
        "reason": "Evaluation completed.",
        "status": status
    }


def test_heuristic_pass_does_not_call_gemini():
    heuristic = MockHeuristicEvaluator(
        make_heuristic_result(status="PASS")
    )
    judge = MockLLMJudge(make_judge_result())

    evaluator = CascadeEvaluator(heuristic, judge)

    result = evaluator.evaluate(
        question="When is my invoice due?",
        context="Invoice due date: January 15, 2027.",
        answer="Invoice due date: January 15, 2027."
    )

    assert result["final_status"] == "PASS"
    assert result["evaluation_path"] == "HEURISTIC_ONLY"
    assert result["llm_judge_evaluation"]["executed"] is False
    assert judge.calls == 0


def test_uncertain_result_is_sent_to_gemini():
    heuristic = MockHeuristicEvaluator(
        make_heuristic_result(status="UNCERTAIN")
    )
    judge = MockLLMJudge(make_judge_result("PASS"))

    evaluator = CascadeEvaluator(heuristic, judge)

    result = evaluator.evaluate(
        question="When is my invoice due?",
        context="Invoice due date: January 15, 2027.",
        answer="The invoice is due in mid-January."
    )

    assert result["final_status"] == "PASS"
    assert result["evaluation_path"] == "HEURISTIC_AND_LLM_JUDGE"
    assert result["llm_judge_evaluation"]["executed"] is True
    assert judge.calls == 1


def test_heuristic_critical_failure_cannot_be_overridden():
    heuristic = MockHeuristicEvaluator(
        make_heuristic_result(
            status="FAIL",
            numbers_supported=False
        )
    )
    judge = MockLLMJudge(make_judge_result("PASS"))

    evaluator = CascadeEvaluator(heuristic, judge)

    result = evaluator.evaluate(
        question="When is my invoice due?",
        context="Invoice due date: January 15, 2027.",
        answer="The invoice is due on January 20, 2027."
    )

    assert result["final_status"] == "FAIL"
    assert result["llm_judge_evaluation"]["status"] == "PASS"
    assert judge.calls == 1


def test_judge_fail_produces_final_fail():
    heuristic = MockHeuristicEvaluator(
        make_heuristic_result(status="UNCERTAIN")
    )
    judge = MockLLMJudge(make_judge_result("FAIL"))

    evaluator = CascadeEvaluator(heuristic, judge)

    result = evaluator.evaluate(
        question="What happens if I pay late?",
        context="The account may receive a late payment fee.",
        answer="Your account will be suspended."
    )

    assert result["final_status"] == "FAIL"
    assert judge.calls == 1


def test_judge_uncertain_produces_final_uncertain():
    heuristic = MockHeuristicEvaluator(
        make_heuristic_result(status="UNCERTAIN")
    )
    judge = MockLLMJudge(make_judge_result("UNCERTAIN"))

    evaluator = CascadeEvaluator(heuristic, judge)

    result = evaluator.evaluate(
        question="When is my invoice due?",
        context="Invoice due date: January 15, 2027.",
        answer="The invoice is due in January."
    )

    assert result["final_status"] == "UNCERTAIN"
    assert judge.calls == 1


def test_empty_context_does_not_call_gemini():
    heuristic = MockHeuristicEvaluator(
        make_heuristic_result(status="FAIL")
    )
    judge = MockLLMJudge(make_judge_result())

    evaluator = CascadeEvaluator(heuristic, judge)

    result = evaluator.evaluate(
        question="What is the premium plan price?",
        context="",
        answer="The premium plan costs 99 dollars."
    )

    assert result["final_status"] == "FAIL"
    assert result["llm_judge_evaluation"]["executed"] is False
    assert judge.calls == 0


def test_judge_execution_error_is_reported():
    heuristic = MockHeuristicEvaluator(
        make_heuristic_result(status="UNCERTAIN")
    )
    judge = MockLLMJudge(error=RuntimeError("API unavailable"))

    evaluator = CascadeEvaluator(heuristic, judge)

    result = evaluator.evaluate(
        question="When is my invoice due?",
        context="Invoice due date: January 15, 2027.",
        answer="The invoice is due in January."
    )

    assert result["final_status"] == "EVALUATION_ERROR"
    assert result["llm_judge_evaluation"]["status"] == "EXECUTION_ERROR"
    assert "API unavailable" in result["llm_judge_evaluation"]["error"]
    assert judge.calls == 1
