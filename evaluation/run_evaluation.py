import json
from pathlib import Path

from evaluation.evaluator import GoldenDatasetEvaluator
from evaluation.report_generator import ReportGenerator


def main():

    dataset_path = (
        Path(__file__).resolve().parent / "golden_dataset.json"
    )

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    evaluator = GoldenDatasetEvaluator()

    results = evaluator.evaluate_dataset(dataset)

    report_generator = ReportGenerator()

    report_path = report_generator.generate_report(results)

    print("\n========== AI QA EVALUATION ==========")
    print(f"Total cases: {results['total']}")
    print(f"Passed: {results['passed']}")
    print(f"Failed: {results['failed']}")
    print(f"Pass Rate: {results['pass_rate']}%")
    print("=====================================")

    print(f"\nReport generated: {report_path}")


if __name__ == "__main__":
    main()