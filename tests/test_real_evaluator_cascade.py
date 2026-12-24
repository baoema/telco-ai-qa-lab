from unittest.mock import Mock

from evaluation.real_evaluator import RealGeminiEvaluator


def make_cascade_result(
    final_status="PASS",
    judge_executed=True
):
    return {
        "heuristic_evaluation": {
            "status": "UNCERTAIN",
            "faithfulness": 0.45,
            "unsupported_numbers": [],
            "unsupported_claims": []
        },
        "llm_judge_evaluation": {
            "executed": judge_executed,
            "status": "PASS" if judge_executed else "NOT_REQUIRED",
            "overall_score": 0.9
        },
        "final_status": final_status,
        "evaluation_path": (
            "HEURISTIC_AND_LLM_JUDGE"
            if judge_executed else "HEURISTIC_ONLY"
        )
    }


def create_evaluator():
    rag_service = Mock()
    cascade_evaluator = Mock()

    evaluator = RealGeminiEvaluator(
        rag_service=rag_service,
        cascade_evaluator=cascade_evaluator
    )

    return evaluator, rag_service, cascade_evaluator


def test_real_evaluator_uses_cascade():
    evaluator, rag_service, cascade = create_evaluator()

    rag_service.generate_answer.return_value = {
        "answer": "The invoice is due in mid-January.",
        "context": [
            "The invoice due date is January 15, 2027."
        ],
        "has_context": True
    }

    cascade.evaluate.return_value = make_cascade_result()

    result = evaluator.evaluate_case({
        "id": "TC001",
        "question": "When is my invoice due?",
        "should_answer": True
    })

    assert result["status"] == "COMPLETED"
    assert result["passed"] is True
    assert result["final_evaluation_status"] == "PASS"
    assert result["llm_judge_executed"] is True
    assert result["evaluation_path"] == "HEURISTIC_AND_LLM_JUDGE"

    cascade.evaluate.assert_called_once()


def test_real_evaluator_records_heuristic_only_path():
    evaluator, rag_service, cascade = create_evaluator()

    rag_service.generate_answer.return_value = {
        "answer": "The invoice is due January 15, 2027.",
        "context": [
            "The invoice due date is January 15, 2027."
        ],
        "has_context": True
    }

    cascade.evaluate.return_value = make_cascade_result(
        final_status="PASS",
        judge_executed=False
    )

    result = evaluator.evaluate_case({
        "id": "TC001",
        "question": "When is my invoice due?",
        "should_answer": True
    })

    assert result["passed"] is True
    assert result["llm_judge_executed"] is False
    assert result["evaluation_path"] == "HEURISTIC_ONLY"


def test_real_evaluator_preserves_cascade_failure():
    evaluator, rag_service, cascade = create_evaluator()

    rag_service.generate_answer.return_value = {
        "answer": "The invoice is due in January.",
        "context": [
            "The invoice due date is January 15, 2027."
        ],
        "has_context": True
    }

    cascade.evaluate.return_value = make_cascade_result(
        final_status="FAIL"
    )

    result = evaluator.evaluate_case({
        "id": "TC001",
        "question": "When is my invoice due?",
        "should_answer": True
    })

    assert result["status"] == "COMPLETED"
    assert result["passed"] is False
    assert result["grounding_passed"] is False
    assert result["final_evaluation_status"] == "FAIL"


def test_dataset_reports_judge_execution_count():
    evaluator, rag_service, cascade = create_evaluator()

    rag_service.generate_answer.side_effect = [
        {
            "answer": "The invoice is due in January.",
            "context": [
                "The invoice due date is January 15, 2027."
            ],
            "has_context": True
        },
        {
            "answer": "The invoice is due January 15, 2027.",
            "context": [
                "The invoice due date is January 15, 2027."
            ],
            "has_context": True
        }
    ]

    cascade.evaluate.side_effect = [
        make_cascade_result(
            final_status="PASS",
            judge_executed=True
        ),
        make_cascade_result(
            final_status="PASS",
            judge_executed=False
        )
    ]

    report = evaluator.evaluate_dataset([
        {
            "id": "TC001",
            "question": "When is my invoice due?",
            "should_answer": True
        },
        {
            "id": "TC002",
            "question": "When is my invoice due?",
            "should_answer": True
        }
    ])

    assert report["total"] == 2
    assert report["completed"] == 2
    assert report["passed"] == 2
    assert report["llm_judge_executions"] == 1
    assert report["llm_judge_execution_errors"] == 0
    assert report["evaluation_strategy"] == (
        "heuristic_then_llm_judge"
    )
