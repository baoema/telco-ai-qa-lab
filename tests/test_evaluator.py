import json
from pathlib import Path

from evaluation.evaluator import GoldenDatasetEvaluator


DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "evaluation"
    / "golden_dataset.json"
)


def test_golden_dataset_evaluation():
    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)

    evaluator = GoldenDatasetEvaluator()

    results = [
        evaluator.evaluate_case(test_case)
        for test_case in dataset
    ]

    for result in results:
        assert result["passed"], (
            f"Test case {result['id']} failed. "
            f"Retrieved context: {result['retrieved_context']}"
        )