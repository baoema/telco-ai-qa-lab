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

        grounded = faithfulness >= 0.5

        return {
            "has_answer": True,
            "grounded": grounded,
            "faithfulness": round(faithfulness, 2),
            "passed": grounded
        }