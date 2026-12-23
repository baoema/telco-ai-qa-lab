
from chatbot.retrieval_pipeline import RetrievalPipeline
from evaluation.answer_evaluator import AnswerEvaluator


class GoldenDatasetEvaluator:

    def __init__(self):
        self.pipeline = RetrievalPipeline()
        self.answer_evaluator = AnswerEvaluator()

    def evaluate_case(self, test_case: dict) -> dict:

        retrieved_context = self.pipeline.retrieve_context(
            test_case["question"]
        )

        context_text = " ".join(retrieved_context)
        relevant_contexts = test_case["relevant_contexts"]

        # 1. Evaluate retrieval
        if test_case["should_answer"]:
            retrieval_passed = (
                len(retrieved_context) > 0
                and test_case["expected_context"].lower()
                in context_text.lower()
            )
        else:
            unavailable_fact = test_case["unavailable_fact"]

            retrieval_passed = (
                unavailable_fact.lower()
                not in context_text.lower()
            )

        # 2. Calculate retrieval metrics
        relevant_retrieved = [
            context
            for context in retrieved_context
            if any(
                expected.lower() in context.lower()
                for expected in relevant_contexts
            )
        ]

        precision_at_k = (
            len(relevant_retrieved) / len(retrieved_context)
            if retrieved_context else 0.0
        )

        matched_contexts = {
            expected
            for expected in relevant_contexts
            if any(
                expected.lower() in context.lower()
                for context in retrieved_context
            )
        }

        recall_at_k = (
            len(matched_contexts) / len(relevant_contexts)
            if relevant_contexts else 0.0
        )

        # 3. Select answer to evaluate
        answer = test_case.get("simulated_answer")

        if answer is None:
            answer = test_case.get("expected_answer")

        answer_result = None
        hallucination_detected = None
        answer_grounding_passed = None

        if answer is not None:

            answer_result = self.answer_evaluator.evaluate_answer(
                answer=answer,
                context=context_text
            )

            hallucination_detected = not answer_result["grounded"]

            expect_hallucination = test_case.get(
                "expect_hallucination",
                False
            )

            answer_grounding_passed = (
                hallucination_detected == expect_hallucination
            )

        # 4. Combine results
        passed = retrieval_passed

        if answer_grounding_passed is not None:
            passed = passed and answer_grounding_passed

        return {
            "id": test_case["id"],
            "passed": passed,
            "retrieval_passed": retrieval_passed,
            "answer_grounding_passed": answer_grounding_passed,
            "hallucination_detected": hallucination_detected,
            "expect_hallucination": test_case.get(
                "expect_hallucination",
                False
            ),
            "faithfulness": (
                answer_result["faithfulness"]
                if answer_result is not None
                else None
            ),
            "precision_at_k": round(precision_at_k, 2),
            "recall_at_k": round(recall_at_k, 2),
            "retrieved_context": retrieved_context
        }

    def evaluate_dataset(self, dataset: list[dict]) -> dict:

        results = [
            self.evaluate_case(test_case)
            for test_case in dataset
        ]

        total = len(results)

        passed = sum(
            1 for result in results if result["passed"]
        )

        failed = total - passed

        pass_rate = (
            (passed / total) * 100
            if total > 0 else 0
        )

        supported_results = [
            result
            for result, test_case in zip(results, dataset)
            if test_case["should_answer"]
        ]

        metric_count = len(supported_results)

        average_precision = (
            sum(
                result["precision_at_k"]
                for result in supported_results
            ) / metric_count
            if metric_count > 0 else 0
        )

        average_recall = (
            sum(
                result["recall_at_k"]
                for result in supported_results
            ) / metric_count
            if metric_count > 0 else 0
        )

        grounding_results = [
            result["faithfulness"]
            for result in supported_results
            if result["faithfulness"] is not None
        ]

        average_faithfulness = (
            sum(grounding_results) / len(grounding_results)
            if grounding_results else 0
        )

        return {
            "total": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": round(pass_rate, 2),
            "average_precision_at_k": round(
                average_precision, 2
            ),
            "average_recall_at_k": round(
                average_recall, 2
            ),
            "average_faithfulness": round(
                average_faithfulness, 2
            ),
            "results": results
        }
