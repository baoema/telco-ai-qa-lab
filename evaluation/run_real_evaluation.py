
import json
from pathlib import Path

from evaluation.real_evaluator import RealGeminiEvaluator
from evaluation.report_generator import ReportGenerator


def main():
    dataset_path = (
        Path(__file__).resolve().parent / "golden_dataset.json"
    )

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    evaluator = RealGeminiEvaluator()

    print("\nStarting real Gemini evaluation...")
    print(f"Test cases: {len(dataset)}")
    print("API calls may consume Gemini quota.\n")

    results = evaluator.evaluate_dataset(dataset)

    report_generator = ReportGenerator()

    report_path = (
        report_generator.reports_dir
        / "gemini_evaluation_report.json"
    )

    report = {
        "evaluation": results
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== REAL GEMINI EVALUATION ==========")
    print(f"Total cases: {results['total']}")
    print(f"Completed: {results['completed']}")
    print(f"Execution errors: {results['execution_errors']}")
    print(f"Passed: {results['passed']}")
    print(f"Failed: {results['failed']}")
    print(f"Pass rate: {results['pass_rate']}%")

    print("\n--- Heuristic Grounding ---")
    print(
        "Average faithfulness: "
        f"{results['average_heuristic_faithfulness']}"
    )

    print("\n--- Individual Results ---")

    for result in results["results"]:
        print(
            f"\n{result['id']} - "
            f"{result['status']} - "
            f"{'PASS' if result['passed'] else 'FAIL'}"
        )

        print(f"Question: {result['question']}")

        if result["status"] == "COMPLETED":
            print(f"Answer: {result['answer']}")
            print(f"Context available: {result['has_context']}")
            print(
                "Abstention detected: "
                f"{result['abstention_detected']}"
            )
            print(
                "Grounding passed: "
                f"{result['grounding_passed']}"
            )
        else:
            print(f"Error: {result['error']}")

    print("\n============================================")
    print(f"Report generated: {report_path}")


if __name__ == "__main__":
    main()
