from evaluation.answer_evaluator import AnswerEvaluator
from evaluation.llm_judge import LLMJudgeEvaluator


class CascadeEvaluator:
    """
    Coordinates heuristic and LLM-based answer evaluation.

    The heuristic evaluator runs first. Gemini is invoked only
    when the heuristic result is not PASS.
    """

    def __init__(
        self,
        heuristic_evaluator=None,
        llm_judge=None
    ):
        self.heuristic_evaluator = (
            heuristic_evaluator or AnswerEvaluator()
        )
        self.llm_judge = llm_judge or LLMJudgeEvaluator()

    def evaluate(
        self,
        question: str,
        context: str,
        answer: str
    ) -> dict:

        heuristic_result = (
            self.heuristic_evaluator.evaluate_answer(
                answer=answer,
                context=context
            )
        )

        heuristic_status = heuristic_result["status"]

        critical_failure = (
            not heuristic_result["has_answer"]
            or not heuristic_result["numbers_supported"]
            or bool(heuristic_result["unsupported_claims"])
        )

        if heuristic_status == "PASS":
            return {
                "heuristic_evaluation": heuristic_result,
                "llm_judge_evaluation": {
                    "executed": False,
                    "status": "NOT_REQUIRED"
                },
                "final_status": "PASS",
                "evaluation_path": "HEURISTIC_ONLY"
            }

        if not context or not context.strip():
            return {
                "heuristic_evaluation": heuristic_result,
                "llm_judge_evaluation": {
                    "executed": False,
                    "status": "NOT_EXECUTED",
                    "reason": "No supporting context available."
                },
                "final_status": "FAIL",
                "evaluation_path": "HEURISTIC_ONLY"
            }

        try:
            judge_result = self.llm_judge.evaluate(
                question=question,
                context=context,
                answer=answer
            )

        except Exception as error:
            return {
                "heuristic_evaluation": heuristic_result,
                "llm_judge_evaluation": {
                    "executed": True,
                    "status": "EXECUTION_ERROR",
                    "error": str(error)
                },
                "final_status": (
                    "FAIL" if critical_failure else "EVALUATION_ERROR"
                ),
                "evaluation_path": "HEURISTIC_AND_LLM_JUDGE"
            }

        if critical_failure:
            final_status = "FAIL"
        else:
            final_status = judge_result["status"]

        return {
            "heuristic_evaluation": heuristic_result,
            "llm_judge_evaluation": {
                "executed": True,
                **judge_result
            },
            "final_status": final_status,
            "evaluation_path": "HEURISTIC_AND_LLM_JUDGE"
        }
