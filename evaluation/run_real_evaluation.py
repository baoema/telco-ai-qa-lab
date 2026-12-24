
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

    print("\n========== REAL GEMINI EVALUATION ==========")
    print(f"Test cases: {len(dataset)}")
    print("Evaluation strategy: Heuristic + LLM-as-a-Judge")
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

    print("\n========== EVALUATION SUMMARY ==========")

    print(f"Total cases: {results['total']}")
    print(f"Completed: {results['completed']}")
    print(f"Execution errors: {results['execution_errors']}")
    print(f"Passed: {results['passed']}")
    print(f"Failed: {results['failed']}")
    print(f"Pass rate: {results['pass_rate']}%")

    print("\n--- Cascade Evaluation ---")

    print(
        f"Evaluation strategy: {results['evaluation_strategy']}"
    )

    print(
        f"LLM Judge executions: {results['llm_judge_executions']}"
    )

    print(
        "LLM Judge execution errors: "
        f"{results['llm_judge_execution_errors']}"
    )

    print("\n--- Heuristic Grounding ---")

    print(
        "Average faithfulness: "
        f"{results['average_heuristic_faithfulness']}"
    )

    print("\n--- Individual Results ---")

    for result in results["results"]:

        print(f"\n{'=' * 50}")
        print(f"Test case: {result['id']}")
        print(f"Execution status: {result['status']}")
        print(f"Question: {result['question']}")

        if result["status"] == "EXECUTION_ERROR":
            print(f"Error: {result.get('error')}")
            continue

        print(
            f"Final result: {result['final_evaluation_status']}"
        )

        print(
            f"Test passed: {'YES' if result['passed'] else 'NO'}"
        )

        print(f"Answer: {result['answer']}")
        print(f"Context available: {result['has_context']}")

        print(
            f"Abstention detected: {result['abstention_detected']}"
        )

        print(f"Evaluation path: {result['evaluation_path']}")

        print("\nHeuristic Evaluation:")

        heuristic = result.get("heuristic_evaluation")

        if heuristic is not None:
            print(f"Status: {heuristic['status']}")
            print(f"Faithfulness: {heuristic['faithfulness']}")
            print(f"Grounded: {heuristic['grounded']}")
            print(
                f"Unsupported numbers: "
                f"{heuristic['unsupported_numbers']}"
            )
            print(
                f"Unsupported claims: "
                f"{heuristic['unsupported_claims']}"
            )
        else:
            print("Not executed.")

        print("\nLLM Judge Evaluation:")

        judge = result["llm_judge_evaluation"]

        print(f"Executed: {judge['executed']}")
        print(f"Status: {judge['status']}")

        if judge["executed"]:
            if judge["status"] == "EXECUTION_ERROR":
                print(f"Error: {judge.get('error')}")
            else:
                print(f"Relevance: {judge.get('relevance')}")
                print(f"Faithfulness: {judge.get('faithfulness')}")
                print(f"Correctness: {judge.get('correctness')}")
                print(f"Completeness: {judge.get('completeness')}")
                print(f"Overall score: {judge.get('overall_score')}")
                print(
                    "Critical unsupported claims: "
                    f"{judge.get('critical_unsupported_claims')}"
                )
                print(f"Reason: {judge.get('reason')}")

    print(f"\n{'=' * 50}")
    print(f"Report generated: {report_path}")
    print("============================================\n")


if __name__ == "__main__":
    main()
