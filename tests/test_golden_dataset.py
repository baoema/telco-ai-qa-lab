import json
from pathlib import Path


DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "evaluation"
    / "golden_dataset.json"
)


def load_dataset():
    with DATASET_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def test_golden_dataset_is_not_empty():
    dataset = load_dataset()

    assert len(dataset) > 0


def test_every_test_case_has_required_fields():
    dataset = load_dataset()

    required_fields = {
        "id",
        "category",
        "question",
        "expected_answer",
        "expected_context",
        "should_answer"
    }

    for test_case in dataset:
        assert required_fields.issubset(test_case.keys())


def test_every_test_case_has_unique_id():
    dataset = load_dataset()

    ids = [test_case["id"] for test_case in dataset]

    assert len(ids) == len(set(ids))


def test_unsupported_questions_should_not_be_answered():
    dataset = load_dataset()

    for test_case in dataset:
        if test_case["should_answer"] is False:
            assert test_case["expected_answer"] is None
            assert test_case["expected_context"] is None