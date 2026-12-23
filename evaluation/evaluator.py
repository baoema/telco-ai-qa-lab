from chatbot.retrieval_pipeline import RetrievalPipeline


class GoldenDatasetEvaluator:

    def __init__(self):
        self.pipeline = RetrievalPipeline()

    def evaluate_case(self, test_case: dict) -> dict:
        retrieved_context = self.pipeline.retrieve_context(
            test_case["question"]
        )

        if test_case["should_answer"]:
            passed = (
                len(retrieved_context) > 0
                and test_case["expected_context"].lower()
                in " ".join(retrieved_context).lower()
            )
        else:
            passed = len(retrieved_context) == 0

        return {
            "id": test_case["id"],
            "passed": passed,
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

        return {
            "total": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": round(pass_rate, 2),
            "results": results
        }