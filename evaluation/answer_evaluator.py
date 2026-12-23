import re


class AnswerEvaluator:

    def evaluate_answer(
        self,
        answer: str,
        context: str
    ) -> dict:

        answer = answer.strip()
        context = context.strip()

        if not answer:
            return {
                "has_answer": False,
                "grounded": False,
                "faithfulness": 0.0,
                "passed": False
            }

        if not context:
            return {
                "has_answer": True,
                "grounded": False,
                "faithfulness": 0.0,
                "passed": False
            }

        answer_words = set(answer.lower().split())
        context_words = set(context.lower().split())

        supported_words = answer_words.intersection(context_words)

        faithfulness = (
            len(supported_words) / len(answer_words)
            if answer_words else 0.0
        )

        # Extract numeric values from answer and context
        answer_numbers = set(
            re.findall(r"\b\d+(?:[.,]\d+)?\b", answer)
        )

        context_numbers = set(
            re.findall(r"\b\d+(?:[.,]\d+)?\b", context)
        )

        # Every number in the answer must exist in the context
        unsupported_numbers = answer_numbers - context_numbers

        numbers_supported = len(unsupported_numbers) == 0

        grounded = (
            faithfulness >= 0.5
            and numbers_supported
        )

        return {
            "has_answer": True,
            "grounded": grounded,
            "faithfulness": round(faithfulness, 2),
            "numbers_supported": numbers_supported,
            "unsupported_numbers": sorted(unsupported_numbers),
            "passed": grounded
        }