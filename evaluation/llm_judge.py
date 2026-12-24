import json
import re

from chatbot.llm_service import LLMService


class LLMJudgeEvaluator:
    """
    Evaluates AI-generated answers using Gemini as an
    independent semantic judge.
    """

    PASS_THRESHOLD = 0.75
    FAIL_THRESHOLD = 0.50

    def __init__(self, llm_service=None):
        self.llm_service = llm_service or LLMService()

    def _build_prompt(
        self,
        question: str,
        context: str,
        answer: str
    ) -> str:

        return f"""
You are an independent AI quality evaluator.

Evaluate the chatbot answer using ONLY the supplied context.

Do not assume that information is correct merely because
the chatbot states it confidently.

Evaluation criteria:

1. relevance:
   Does the answer address the user's question?

2. faithfulness:
   Are the answer's claims supported by the supplied context?

3. correctness:
   Is the information factually consistent with the context?

4. completeness:
   Does the answer provide enough information to address
   the question without adding unsupported details?

Scoring rules:
- Return a score between 0.0 and 1.0 for each criterion.
- 1.0 means fully satisfactory.
- 0.0 means completely unsatisfactory.
- Do not reward unsupported claims.
- If the context is insufficient, an appropriate abstention
  can receive a high score.
- An answer that invents prices, dates, fees, or policies
  must be penalized.
- Identify critical unsupported claims explicitly.

Return ONLY a valid JSON object with this structure:

{{
    "relevance": 0.0,
    "faithfulness": 0.0,
    "correctness": 0.0,
    "completeness": 0.0,
    "critical_unsupported_claims": [],
    "reason": "Brief explanation"
}}

QUESTION:
{question}

CONTEXT:
{context}

CHATBOT ANSWER:
{answer}
"""

    def _extract_json(self, response: str) -> dict:
        cleaned_response = response.strip()

        cleaned_response = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned_response,
            flags=re.IGNORECASE
        )

        cleaned_response = re.sub(
            r"\s*```$",
            "",
            cleaned_response
        )

        try:
            result = json.loads(cleaned_response)
        except json.JSONDecodeError as error:
            raise ValueError(
                "Gemini returned an invalid JSON response."
            ) from error

        if not isinstance(result, dict):
            raise ValueError(
                "Gemini evaluation must be a JSON object."
            )

        return result

    def _validate_result(self, result: dict) -> dict:
        required_scores = [
            "relevance",
            "faithfulness",
            "correctness",
            "completeness"
        ]

        for criterion in required_scores:
            if criterion not in result:
                raise ValueError(
                    f"Missing evaluation criterion: {criterion}"
                )

            score = result[criterion]

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not 0.0 <= score <= 1.0
            ):
                raise ValueError(
                    f"Invalid score for {criterion}: {score}"
                )

        unsupported_claims = result.get(
            "critical_unsupported_claims"
        )

        if (
            not isinstance(unsupported_claims, list)
            or not all(
                isinstance(claim, str)
                for claim in unsupported_claims
            )
        ):
            raise ValueError(
                "critical_unsupported_claims must be a list of strings."
            )

        reason = result.get("reason")

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                "Gemini must provide an evaluation reason."
            )

        return result

    def _classify_result(self, result: dict) -> str:
        scores = [
            result["relevance"],
            result["faithfulness"],
            result["correctness"],
            result["completeness"]
        ]

        if result["critical_unsupported_claims"]:
            return "FAIL"

        if any(score < self.FAIL_THRESHOLD for score in scores):
            return "FAIL"

        if all(score >= self.PASS_THRESHOLD for score in scores):
            return "PASS"

        return "UNCERTAIN"

    def evaluate(
        self,
        question: str,
        context: str,
        answer: str
    ) -> dict:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not answer or not answer.strip():
            raise ValueError("Answer cannot be empty.")

        if not context or not context.strip():
            raise ValueError("Context cannot be empty.")

        prompt = self._build_prompt(
            question=question.strip(),
            context=context.strip(),
            answer=answer.strip()
        )

        response = self.llm_service.generate_response(prompt)

        result = self._extract_json(response)
        result = self._validate_result(result)

        scores = {
            criterion: round(float(result[criterion]), 2)
            for criterion in (
                "relevance",
                "faithfulness",
                "correctness",
                "completeness"
            )
        }

        overall_score = round(
            sum(scores.values()) / len(scores),
            2
        )

        evaluation = {
            **scores,
            "overall_score": overall_score,
            "critical_unsupported_claims": (
                result["critical_unsupported_claims"]
            ),
            "reason": result["reason"].strip()
        }

        evaluation["status"] = self._classify_result(
            evaluation
        )

        return evaluation
