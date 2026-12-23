import json

from evaluation.report_generator import ReportGenerator


def test_report_generator_creates_json_file(tmp_path):
    generator = ReportGenerator()

    generator.reports_dir = tmp_path

    evaluation_results = {
        "total": 4,
        "passed": 4,
        "failed": 0,
        "pass_rate": 100.0,
        "results": []
    }

    report_path = generator.generate_report(evaluation_results)

    report_file = tmp_path / "evaluation_report.json"

    assert report_file.exists()
    assert report_path == str(report_file)

    with report_file.open(encoding="utf-8") as file:
        report = json.load(file)

    assert report["evaluation"]["pass_rate"] == 100.0
    assert report["evaluation"]["total"] == 4
    assert "timestamp" in report