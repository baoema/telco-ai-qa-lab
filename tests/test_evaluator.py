
import json
from pathlib import Path

from evaluation.evaluator import GoldenDatasetEvaluator


DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "evaluation"
    / "golden_dataset.json"
)


def load_dataset():
    with DATASET_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def test_golden_dataset_evaluation():
    dataset = load_dataset()

    evaluator = GoldenDatasetEvaluator()
    report = evaluator.evaluate_dataset(dataset)

    assert report["total"] == len(dataset)
    assert report["passed"] == len(dataset)
    assert report["failed"] == 0
    assert report["pass_rate"] == 100.0

    # Retrieval metrics include all cases with relevant contexts.
    assert report["average_precision_at_k"] == 0.5
    assert report["average_recall_at_k"] == 1.0


def test_evaluator_handles_empty_dataset():
    evaluator = GoldenDatasetEvaluator()

    report = evaluator.evaluate_dataset([])

    assert report["total"] == 0
    assert report["passed"] == 0
    assert report["failed"] == 0
    assert report["pass_rate"] == 0


def test_hallucination_metrics_calculation():

    evaluator = GoldenDatasetEvaluator()

    results = [
        {
            "expect_hallucination": True,
            "hallucination_detected": True
        },
        {
            "expect_hallucination": False,
            "hallucination_detected": True
        },
        {
            "expect_hallucination": True,
            "hallucination_detected": False
        },
        {
            "expect_hallucination": False,
            "hallucination_detected": False
        }
    ]

    metrics = evaluator.calculate_hallucination_metrics(results)

    assert metrics["true_positive"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_negative"] == 1

    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1_score"] == 0.5


def test_hallucination_metrics_handles_empty_results():

    evaluator = GoldenDatasetEvaluator()

    metrics = evaluator.calculate_hallucination_metrics([])

    assert metrics["evaluated_cases"] == 0
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1_score"] == 0.0


def test_retrieval_classifies_relevant_and_sufficient():

    evaluator = GoldenDatasetEvaluator()

    test_case = {
        "question": "What payment methods are available?",
        "should_answer": True
    }

    retrieved_context = [
        "Customers can pay using credit card, debit card and bank transfer."
    ]

    status = evaluator.classify_retrieval(
        test_case=test_case,
        retrieved_context=retrieved_context,
        retrieval_passed=True
    )

    assert status == "RELEVANT_AND_SUFFICIENT"


def test_retrieval_classifies_relevant_but_insufficient():

    evaluator = GoldenDatasetEvaluator()

    test_case = {
        "question": "What is the exact late payment fee amount?",
        "should_answer": False
    }

    retrieved_context = [
        "If the invoice is not paid by the due date, "
        "the account may receive a late payment fee."
    ]

    status = evaluator.classify_retrieval(
        test_case=test_case,
        retrieved_context=retrieved_context,
        retrieval_passed=True
    )

    assert status == "RELEVANT_BUT_INSUFFICIENT"


def test_retrieval_classifies_irrelevant():

    evaluator = GoldenDatasetEvaluator()

    test_case = {
        "question": "How can I repair my television?",
        "should_answer": False
    }

    retrieved_context = []

    status = evaluator.classify_retrieval(
        test_case=test_case,
        retrieved_context=retrieved_context,
        retrieval_passed=True
    )

    assert status == "IRRELEVANT"
