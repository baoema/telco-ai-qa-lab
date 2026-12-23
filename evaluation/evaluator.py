from chatbot.retrieval_pipeline import RetrievalPipeline


class GoldenDatasetEvaluator:

    def __init__(self):
        self.pipeline = RetrievalPipeline()

    def evaluate_case(self, test_case: dict) -> dict:
        retrieved_context = self.pipeline.retrieve_context(
            test_case["question"]
        )

        context_text = " ".join(retrieved_context).lower()
        relevant_contexts = test_case["relevant_contexts"]

        if test_case["should_answer"]:

            passed = (
                len(retrieved_context) > 0
                and test_case["expected_context"].lower()
                in context_text
            )

        else:
            unavailable_fact = test_case["unavailable_fact"]

            # The specific unavailable fact must not appear
            # in the retrieved context.
            passed = (
                unavailable_fact.lower() not in context_text
            )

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

        return {
            "id": test_case["id"],
            "passed": passed,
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
            "results": results
        }