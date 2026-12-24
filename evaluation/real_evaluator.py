import re

from chatbot.rag_service import RAGService
from evaluation.answer_evaluator import AnswerEvaluator
from evaluation.cascade_evaluator import CascadeEvaluator


class RealGeminiEvaluator:
    """
    Evaluates real Gemini responses using the golden dataset.

    Uses cascade evaluation by default:
    1. Heuristic evaluation.
    2. Gemini LLM Judge when required.

    Legacy heuristic-only mode is preserved for backward
    compatibility with existing tests.
    """

    ABSTENTION_PATTERNS = [
        r"not enough information",
        r"do not have enough information",
        r"don't have enough information",
        r"cannot determine",
        r"can't determine",
        r"cannot answer",
        r"can't answer",
        r"not specified",
        r"not provided",
        r"does not specify",
        r"not available in the provided context",
        r"unable to provide"
    ]

    def __init__(
        self,
        rag_service=None,
        answer_evaluator=None,
        cascade_evaluator=None
    ):
        self.rag_service = rag_service or RAGService()

        self.answer_evaluator = (
            answer_evaluator or AnswerEvaluator()
        )

        self.use_legacy_evaluator = (
            answer_evaluator is not None
            and cascade_evaluator is None
        )

        self.cascade_evaluator = cascade_evaluator

        if not self.use_legacy_evaluator and self.cascade_evaluator is None:
            self.cascade_evaluator = CascadeEvaluator(
                heuristic_evaluator=self.answer_evaluator
            )

    def _detect_abstention(self, answer: str) -> bool:
        if not answer:
            return False

        return any(
            re.search(pattern, answer, re.IGNORECASE)
            for pattern in self.ABSTENTION_PATTERNS
        )

    def evaluate_case(self, test_case: dict) -> dict:
        case_id = test_case["id"]
        question = test_case["question"]

        should_answer = test_case["should_answer"]

        allow_abstention = test_case.get(
            "allow_abstention",
            not should_answer
        )

        try:
            rag_result = self.rag_service.generate_answer(question)

            answer = rag_result["answer"]
            context_chunks = rag_result["context"]
            context = "\n\n".join(context_chunks)

            has_context = rag_result["has_context"]
            abstention_detected = self._detect_abstention(answer)

            answer_result = None
            cascade_result = None

            if abstention_detected:
                behavior_passed = allow_abstention
                grounding_passed = None
                passed = behavior_passed

            elif should_answer and has_context:

                if self.use_legacy_evaluator:
                    answer_result = (
                        self.answer_evaluator.evaluate_answer(
                            answer=answer,
                            context=context
                        )
                    )

                    behavior_passed = True
                    grounding_passed = answer_result["grounded"]
                    passed = grounding_passed

                else:
                    cascade_result = self.cascade_evaluator.evaluate(
                        question=question,
                        context=context,
                        answer=answer
                    )

                    behavior_passed = True

                    grounding_passed = (
                        cascade_result["final_status"] == "PASS"
                    )

                    passed = grounding_passed

            else:
                behavior_passed = False
                grounding_passed = False
                passed = False

            if cascade_result is not None:
                heuristic_result = (
                    cascade_result["heuristic_evaluation"]
                )

                judge_result = (
                    cascade_result["llm_judge_evaluation"]
                )

                faithfulness = heuristic_result["faithfulness"]

                unsupported_numbers = (
                    heuristic_result["unsupported_numbers"]
                )

                unsupported_claims = (
                    heuristic_result["unsupported_claims"]
                )

                final_evaluation_status = (
                    cascade_result["final_status"]
                )

                evaluation_path = (
                    cascade_result["evaluation_path"]
                )

                judge_executed = judge_result["executed"]

            elif answer_result is not None:
                faithfulness = answer_result["faithfulness"]

                unsupported_numbers = (
                    answer_result["unsupported_numbers"]
                )

                unsupported_claims = (
                    answer_result["unsupported_claims"]
                )

                final_evaluation_status = (
                    "PASS" if passed else "FAIL"
                )

                evaluation_path = "LEGACY_HEURISTIC_ONLY"
                judge_result = {
                    "executed": False,
                    "status": "NOT_REQUIRED"
                }

                judge_executed = False

            else:
                faithfulness = None
                unsupported_numbers = []
                unsupported_claims = []

                final_evaluation_status = (
                    "PASS" if passed else "FAIL"
                )

                evaluation_path = "ABSTENTION_OR_BEHAVIOR_CHECK"

                judge_result = {
                    "executed": False,
                    "status": "NOT_REQUIRED"
                }

                judge_executed = False

            return {
                "id": case_id,
                "question": question,
                "status": "COMPLETED",
                "passed": passed,
                "behavior_passed": behavior_passed,
                "grounding_passed": grounding_passed,
                "final_evaluation_status": final_evaluation_status,
                "abstention_detected": abstention_detected,
                "allow_abstention": allow_abstention,
                "has_context": has_context,
                "should_answer": should_answer,
                "answer": answer,
                "context": context_chunks,
                "faithfulness": faithfulness,
                "unsupported_numbers": unsupported_numbers,
                "unsupported_claims": unsupported_claims,
                "evaluation_path": evaluation_path,
                "heuristic_evaluation": (
                    cascade_result["heuristic_evaluation"]
                    if cascade_result is not None else answer_result
                ),
                "llm_judge_evaluation": judge_result,
                "llm_judge_executed": judge_executed
            }

        except Exception as error:
            return {
                "id": case_id,
                "question": question,
                "status": "EXECUTION_ERROR",
                "passed": False,
                "behavior_passed": False,
                "grounding_passed": None,
                "final_evaluation_status": "EXECUTION_ERROR",
                "abstention_detected": None,
                "allow_abstention": allow_abstention,
                "has_context": None,
                "should_answer": should_answer,
                "answer": None,
                "context": [],
                "faithfulness": None,
                "unsupported_numbers": [],
                "unsupported_claims": [],
                "evaluation_path": None,
                "heuristic_evaluation": None,
                "llm_judge_evaluation": {
                    "executed": False,
                    "status": "NOT_EXECUTED"
                },
                "llm_judge_executed": False,
                "error": str(error)
            }

    def evaluate_dataset(self, dataset: list[dict]) -> dict:
        results = [
            self.evaluate_case(test_case)
            for test_case in dataset
        ]

        completed_results = [
            result for result in results
            if result["status"] == "COMPLETED"
        ]

        execution_errors = [
            result for result in results
            if result["status"] == "EXECUTION_ERROR"
        ]

        passed = sum(
            1 for result in completed_results
            if result["passed"]
        )

        failed = len(completed_results) - passed
        total = len(results)

        pass_rate = (
            passed / len(completed_results) * 100
            if completed_results else 0.0
        )

        grounding_results = [
            result["faithfulness"]
            for result in completed_results
            if result["faithfulness"] is not None
        ]

        average_faithfulness = (
            sum(grounding_results) / len(grounding_results)
            if grounding_results else 0.0
        )

        judge_executions = sum(
            1 for result in completed_results
            if result["llm_judge_executed"]
        )

        judge_errors = sum(
            1 for result in completed_results
            if result["llm_judge_evaluation"]["status"]
            == "EXECUTION_ERROR"
        )

        return {
            "evaluation_type": "real_gemini",
            "evaluation_strategy": "heuristic_then_llm_judge",
            "total": total,
            "completed": len(completed_results),
            "execution_errors": len(execution_errors),
            "passed": passed,
            "failed": failed,
            "pass_rate": round(pass_rate, 2),
            "average_heuristic_faithfulness": round(
                average_faithfulness, 2
            ),
            "llm_judge_executions": judge_executions,
            "llm_judge_execution_errors": judge_errors,
            "results": results
        }
