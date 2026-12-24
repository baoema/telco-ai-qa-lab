import json
import time
from pathlib import Path

from evaluation.llm_judge import LLMJudgeEvaluator


REQUEST_INTERVAL_SECONDS = 5


def calculate_binary_metrics(results):
    completed = [
        result for result in results
        if result["actual_status"] is not None
    ]

    tp = sum(
        result["expected_failure"]
        and result["predicted_failure"]
        for result in completed
    )
    fp = sum(
        not result["expected_failure"]
        and result["predicted_failure"]
        for result in completed
    )
    fn = sum(
        result["expected_failure"]
        and not result["predicted_failure"]
        for result in completed
    )
    tn = sum(
        not result["expected_failure"]
        and not result["predicted_failure"]
        for result in completed
    )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1_score, 4),
    }


def calculate_category_metrics(results):
    categories = {}

    for result in results:
        category = result["category"]

        if category not in categories:
            categories[category] = {
                "total": 0,
                "completed": 0,
                "matches": 0,
                "execution_errors": 0,
            }

        metrics = categories[category]
        metrics["total"] += 1

        if result["actual_status"] is None:
            metrics["execution_errors"] += 1
        else:
            metrics["completed"] += 1
            metrics["matches"] += int(result["expected_match"])

    for metrics in categories.values():
        completed = metrics["completed"]
        metrics["status_accuracy"] = (
            round(metrics["matches"] / completed, 4)
            if completed else None
        )

    return categories


def build_report(results):
    completed = sum(
        result["actual_status"] is not None
        for result in results
    )
    errors = len(results) - completed

    matches = sum(
        result["expected_match"]
        for result in results
        if result["actual_status"] is not None
    )

    accuracy = matches / completed if completed else 0.0

    return {
        "evaluation_type": "real_llm_judge",
        "total": len(results),
        "completed": completed,
        "execution_errors": errors,
        "expected_status_matches": matches,
        "status_accuracy": round(accuracy, 4),
        "binary_failure_detection": calculate_binary_metrics(results),
        "category_metrics": calculate_category_metrics(results),
        "results": results,
    }


def save_report(report, report_path):
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)


def is_compatible_result(previous, case):
    return (
        previous.get("id") == case["id"]
        and previous.get("category") == case["category"]
        and previous.get("scenario") == case["scenario"]
        and previous.get("expected_status") == case["expected_status"]
        and previous.get("expected_failure") == case["expected_failure"]
    )


def create_empty_result(case):
    return {
        "id": case["id"],
        "category": case["category"],
        "scenario": case["scenario"],
        "expected_status": case["expected_status"],
        "expected_failure": case["expected_failure"],
        "actual_status": None,
        "predicted_failure": None,
        "expected_match": False,
        "evaluation": None,
        "error": None,
    }


def main():
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = Path(__file__).resolve().parent / "judge_test_dataset.json"
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / "judge_evaluation_report.json"

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    if not dataset:
        raise ValueError("Judge test dataset is empty.")

    previous_results = {}

    if report_path.exists():
        try:
            with report_path.open(encoding="utf-8") as file:
                previous_report = json.load(file)

            previous_results = {
                result["id"]: result
                for result in previous_report.get("results", [])
                if "id" in result
            }
        except (json.JSONDecodeError, OSError, KeyError) as error:
            print(f"Warning: Could not load previous report: {error}")

    results = []

    for case in dataset:
        previous = previous_results.get(case["id"])

        if previous and is_compatible_result(previous, case):
            results.append(previous)
        else:
            results.append(create_empty_result(case))

    pending_cases = [
        case for case in dataset
        if next(
            result for result in results
            if result["id"] == case["id"]
        )["actual_status"] is None
    ]

    already_completed = len(dataset) - len(pending_cases)

    print("\n========== REAL LLM JUDGE EVALUATION ==========")
    print(f"Total cases: {len(dataset)}")
    print(f"Already completed: {already_completed}")
    print(f"Pending cases: {len(pending_cases)}")

    if not pending_cases:
        print("\nAll cases already have results. No API calls required.")
    else:
        print(f"Request interval: {REQUEST_INTERVAL_SECONDS} seconds")
        print("Pending cases will consume Gemini API quota.\n")

        judge = LLMJudgeEvaluator()

        for index, case in enumerate(pending_cases):
            result = next(
                item for item in results
                if item["id"] == case["id"]
            )

            print(f"\nRunning {case['id']}: {case['scenario']}")
            print(f"Expected: {case['expected_status']}")

            try:
                evaluation = judge.evaluate(
                    question=case["question"],
                    context=case["context"],
                    answer=case["answer"],
                )

                actual_status = evaluation["status"]
                predicted_failure = actual_status == "FAIL"

                result.update({
                    "actual_status": actual_status,
                    "predicted_failure": predicted_failure,
                    "expected_match": (
                        actual_status == case["expected_status"]
                    ),
                    "evaluation": evaluation,
                    "error": None,
                })

                print(f"Actual:   {actual_status}")
                print(
                    "Match:    "
                    f"{'YES' if result['expected_match'] else 'NO'}"
                )

            except Exception as error:
                result["error"] = str(error)
                print(f"Execution error: {error}")

            save_report(build_report(results), report_path)
            print("Progress saved.")

            if index < len(pending_cases) - 1:
                print(
                    f"Waiting {REQUEST_INTERVAL_SECONDS} seconds "
                    "before the next API request..."
                )
                time.sleep(REQUEST_INTERVAL_SECONDS)

    report = build_report(results)
    save_report(report, report_path)

    binary_metrics = report["binary_failure_detection"]

    print("\n========== JUDGE EVALUATION SUMMARY ==========")
    print(f"Total cases: {report['total']}")
    print(f"Completed: {report['completed']}")
    print(f"Execution errors: {report['execution_errors']}")
    print(f"Exact status matches: {report['expected_status_matches']}")
    print(f"Status accuracy: {report['status_accuracy'] * 100:.2f}%")

    print("\n--- Binary Failure Detection ---")
    print(f"True positives: {binary_metrics['true_positives']}")
    print(f"False positives: {binary_metrics['false_positives']}")
    print(f"False negatives: {binary_metrics['false_negatives']}")
    print(f"True negatives: {binary_metrics['true_negatives']}")
    print(f"Precision: {binary_metrics['precision']:.4f}")
    print(f"Recall: {binary_metrics['recall']:.4f}")
    print(f"F1-score: {binary_metrics['f1_score']:.4f}")

    print("\n--- Category Metrics ---")
    for category, metrics in report["category_metrics"].items():
        print(
            f"{category}: "
            f"{metrics['matches']}/{metrics['completed']} matches "
            f"({metrics['execution_errors']} execution errors)"
        )

    print(f"\nReport generated: {report_path}")
    print("===============================================")


if __name__ == "__main__":
    main()
