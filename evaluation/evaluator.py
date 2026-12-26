
import re

from chatbot.retrieval_pipeline import RetrievalPipeline
from evaluation.answer_evaluator import AnswerEvaluator


class GoldenDatasetEvaluator:

    STOPWORDS = {
        "how", "can", "i", "the", "a", "an", "is",
        "are", "on", "in", "of", "to", "and", "or",
        "what", "when", "where", "do", "does"
    }

    def __init__(self):
        self.pipeline = RetrievalPipeline()
        self.answer_evaluator = AnswerEvaluator()

    def calculate_query_overlap(
        self,
        query: str,
        retrieved_context: list[str]
    ) -> float:

        query_words = set(
            re.findall(r"\w+", query.lower())
        )

        query_words -= self.STOPWORDS

        if not query_words:
            return 0.0

        context_words = set()

        for chunk in retrieved_context:
            context_words.update(
                re.findall(r"\w+", chunk.lower())
            )

        matched_words = query_words.intersection(context_words)

        return round(
            len(matched_words) / len(query_words),
            2
        )

    def classify_retrieval(
        self,
        test_case: dict,
        retrieved_context: list[str],
        retrieval_passed: bool
    ) -> str:

        if retrieval_passed and test_case["should_answer"]:
            return "RELEVANT_AND_SUFFICIENT"

        overlap = self.calculate_query_overlap(
            test_case["question"],
            retrieved_context
        )

        if overlap >= 0.4:
            return "RELEVANT_BUT_INSUFFICIENT"

        return "IRRELEVANT"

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

        # 2. Classify retrieval quality
        retrieval_status = self.classify_retrieval(
            test_case,
            retrieved_context,
            retrieval_passed
        )

        query_overlap = self.calculate_query_overlap(
            test_case["question"],
            retrieved_context
        )

        # 3. Calculate retrieval metrics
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

        # 4. Select answer to evaluate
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

        # 5. Combine results
        passed = retrieval_passed

        if answer_grounding_passed is not None:
            passed = passed and answer_grounding_passed

        return {
            "id": test_case["id"],
            "passed": passed,
            "retrieval_passed": retrieval_passed,
            "retrieval_status": retrieval_status,
            "query_overlap": query_overlap,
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

    def calculate_hallucination_metrics(
        self,
        results: list[dict]
    ) -> dict:

        evaluated_results = [
            result
            for result in results
            if result["hallucination_detected"] is not None
        ]

        true_positive = 0
        false_positive = 0
        false_negative = 0
        true_negative = 0

        for result in evaluated_results:

            expected = result["expect_hallucination"]
            detected = result["hallucination_detected"]

            if expected and detected:
                true_positive += 1
            elif not expected and detected:
                false_positive += 1
            elif expected and not detected:
                false_negative += 1
            else:
                true_negative += 1

        precision = (
            true_positive / (true_positive + false_positive)
            if (true_positive + false_positive) > 0
            else 0.0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if (true_positive + false_negative) > 0
            else 0.0
        )

        f1_score = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "evaluated_cases": len(evaluated_results),
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
            "precision": round(precision, 2),
            "recall": round(recall, 2),
            "f1_score": round(f1_score, 2)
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

        retrieval_results = [
            result
            for result, test_case in zip(results, dataset)
            if test_case["relevant_contexts"]
        ]

        retrieval_count = len(retrieval_results)

        average_precision = (
            sum(
                result["precision_at_k"]
                for result in retrieval_results
            ) / retrieval_count
            if retrieval_count > 0 else 0
        )

        average_recall = (
            sum(
                result["recall_at_k"]
                for result in retrieval_results
            ) / retrieval_count
            if retrieval_count > 0 else 0
        )

        answer_results = [
            result
            for result, test_case in zip(results, dataset)
            if test_case["should_answer"]
        ]

        grounding_results = [
            result["faithfulness"]
            for result in answer_results
            if result["faithfulness"] is not None
        ]

        average_faithfulness = (
            sum(grounding_results) / len(grounding_results)
            if grounding_results else 0
        )

        retrieval_status_counts = {
            "RELEVANT_AND_SUFFICIENT": 0,
            "RELEVANT_BUT_INSUFFICIENT": 0,
            "IRRELEVANT": 0
        }

        for result in results:
            retrieval_status_counts[result["retrieval_status"]] += 1

        hallucination_metrics = (
            self.calculate_hallucination_metrics(results)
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
            "retrieval_status_counts": retrieval_status_counts,
            "hallucination_metrics": hallucination_metrics,
            "results": results
        }

