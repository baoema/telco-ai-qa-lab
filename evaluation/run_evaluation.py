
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

    hallucination_metrics = results["hallucination_metrics"]
    retrieval_status_counts = results["retrieval_status_counts"]

    print("\n========== AI QA EVALUATION ==========")

    print("\n--- General Results ---")
    print(f"Total cases: {results['total']}")
    print(f"Passed: {results['passed']}")
    print(f"Failed: {results['failed']}")
    print(f"Pass Rate: {results['pass_rate']}%")

    print("\n--- Retrieval Metrics ---")
    print(
        f"Average Precision@K: "
        f"{results['average_precision_at_k']}"
    )
    print(
        f"Average Recall@K: "
        f"{results['average_recall_at_k']}"
    )

    print("\n--- Retrieval Classification ---")
    print(
        f"Relevant and sufficient: "
        f"{retrieval_status_counts['RELEVANT_AND_SUFFICIENT']}"
    )
    print(
        f"Relevant but insufficient: "
        f"{retrieval_status_counts['RELEVANT_BUT_INSUFFICIENT']}"
    )
    print(
        f"Irrelevant: "
        f"{retrieval_status_counts['IRRELEVANT']}"
    )

    print("\n--- Answer Grounding ---")
    print(
        f"Average Faithfulness: "
        f"{results['average_faithfulness']}"
    )

    print("\n--- Hallucination Detection Metrics ---")
    print(
        f"Evaluated cases: "
        f"{hallucination_metrics['evaluated_cases']}"
    )
    print(
        f"True Positives: "
        f"{hallucination_metrics['true_positive']}"
    )
    print(
        f"False Positives: "
        f"{hallucination_metrics['false_positive']}"
    )
    print(
        f"False Negatives: "
        f"{hallucination_metrics['false_negative']}"
    )
    print(
        f"True Negatives: "
        f"{hallucination_metrics['true_negative']}"
    )
    print(
        f"Precision: "
        f"{hallucination_metrics['precision']}"
    )
    print(
        f"Recall: "
        f"{hallucination_metrics['recall']}"
    )
    print(
        f"F1-score: "
        f"{hallucination_metrics['f1_score']}"
    )

    print("\n=====================================")
    print(f"Report generated: {report_path}")


if __name__ == "__main__":
    main()
