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


def test_evaluator_handles_empty_dataset():
    evaluator = GoldenDatasetEvaluator()

    report = evaluator.evaluate_dataset([])

    assert report["total"] == 0
    assert report["passed"] == 0
    assert report["failed"] == 0
    assert report["pass_rate"] == 0