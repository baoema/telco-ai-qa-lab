import json
from pathlib import Path

from evaluation.llm_judge import LLMJudgeEvaluator


def main():
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = (
        Path(__file__).resolve().parent / "judge_test_dataset.json"
    )
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)

    judge = LLMJudgeEvaluator()
    results = []

    print("\n========== REAL LLM JUDGE EVALUATION ==========")
    print(f"Test cases: {len(dataset)}")
    print("This execution will consume Gemini API quota.\n")

    for case in dataset:
        print(f"Running {case['id']}: {case['scenario']}")

        result = {
            "id": case["id"],
            "scenario": case["scenario"],
            "expected_status": case["expected_status"],
            "actual_status": None,
            "expected_match": False,
            "evaluation": None,
            "error": None,
        }

        try:
            evaluation = judge.evaluate(
                question=case["question"],
                context=case["context"],
                answer=case["answer"],
            )

            result["actual_status"] = evaluation["status"]
            result["expected_match"] = (
                evaluation["status"] == case["expected_status"]
            )
            result["evaluation"] = evaluation

            print(f"Expected: {case['expected_status']}")
            print(f"Actual:   {evaluation['status']}")
            print(
                "Match:    "
                f"{'YES' if result['expected_match'] else 'NO'}"
            )

        except Exception as error:
            result["error"] = str(error)
            print(f"Execution error: {error}")

        results.append(result)

    completed = sum(
        result["evaluation"] is not None
        for result in results
    )
    errors = len(results) - completed
    matches = sum(
        result["expected_match"]
        for result in results
    )

    report = {
        "evaluation_type": "real_llm_judge",
        "total": len(results),
        "completed": completed,
        "execution_errors": errors,
        "expected_status_matches": matches,
        "expected_status_match_rate": round(
            matches / len(results) * 100, 2
        ) if results else 0,
        "results": results,
    }

    report_path = reports_dir / "judge_evaluation_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== JUDGE EVALUATION SUMMARY ==========")
    print(f"Total cases: {len(results)}")
    print(f"Completed: {completed}")
    print(f"Execution errors: {errors}")
    print(f"Expected status matches: {matches}")
    print(
        f"Match rate: {report['expected_status_match_rate']}%"
    )
    print(f"Report generated: {report_path}")
    print("===============================================")


if __name__ == "__main__":
    main()
