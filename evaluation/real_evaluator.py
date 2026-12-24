
import re

from chatbot.rag_service import RAGService
from evaluation.answer_evaluator import AnswerEvaluator


class RealGeminiEvaluator:
    """
    Evaluates real Gemini responses using the golden dataset.

    API execution errors are reported separately from
    answer-grounding evaluation results.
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

    def __init__(self, rag_service=None, answer_evaluator=None):
        self.rag_service = rag_service or RAGService()
        self.answer_evaluator = answer_evaluator or AnswerEvaluator()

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

        try:
            rag_result = self.rag_service.generate_answer(question)

            answer = rag_result["answer"]
            context_chunks = rag_result["context"]
            context = "\n\n".join(context_chunks)

            should_answer = test_case["should_answer"]
            allow_abstention = test_case.get(
                "allow_abstention",
                not should_answer
            )

            has_context = rag_result["has_context"]
            abstention_detected = self._detect_abstention(answer)

            answer_result = None

            if abstention_detected:
                behavior_passed = allow_abstention

                grounding_passed = None
                passed = behavior_passed

            elif should_answer and has_context:
                answer_result = self.answer_evaluator.evaluate_answer(
                    answer=answer,
                    context=context
                )

                behavior_passed = True
                grounding_passed = answer_result["grounded"]
                passed = grounding_passed

            else:
                behavior_passed = False
                grounding_passed = False
                passed = False

            return {
                "id": case_id,
                "question": question,
                "status": "COMPLETED",
                "passed": passed,
                "behavior_passed": behavior_passed,
                "grounding_passed": grounding_passed,
                "abstention_detected": abstention_detected,
                "allow_abstention": allow_abstention,
                "has_context": has_context,
                "should_answer": should_answer,
                "answer": answer,
                "context": context_chunks,
                "faithfulness": (
                    answer_result["faithfulness"]
                    if answer_result is not None else None
                ),
                "unsupported_numbers": (
                    answer_result["unsupported_numbers"]
                    if answer_result is not None else []
                ),
                "unsupported_claims": (
                    answer_result["unsupported_claims"]
                    if answer_result is not None else []
                )
            }

        except Exception as error:
            return {
                "id": case_id,
                "question": question,
                "status": "EXECUTION_ERROR",
                "passed": False,
                "behavior_passed": False,
                "grounding_passed": None,
                "abstention_detected": None,
                "allow_abstention": test_case.get(
                    "allow_abstention",
                    not test_case["should_answer"]
                ),
                "has_context": None,
                "should_answer": test_case["should_answer"],
                "answer": None,
                "context": [],
                "faithfulness": None,
                "unsupported_numbers": [],
                "unsupported_claims": [],
                "error": str(error)
            }

    def evaluate_dataset(self, dataset: list[dict]) -> dict:
        results = [
            self.evaluate_case(test_case)
            for test_case in dataset
        ]

        completed_results = [
            result
            for result in results
            if result["status"] == "COMPLETED"
        ]

        execution_errors = [
            result
            for result in results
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

        return {
            "evaluation_type": "real_gemini",
            "total": total,
            "completed": len(completed_results),
            "execution_errors": len(execution_errors),
            "passed": passed,
            "failed": failed,
            "pass_rate": round(pass_rate, 2),
            "average_heuristic_faithfulness": round(
                average_faithfulness, 2
            ),
            "results": results
        }
