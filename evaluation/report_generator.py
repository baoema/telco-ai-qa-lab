import json
from pathlib import Path
from datetime import datetime, timezone


class ReportGenerator:

    def __init__(self):
        self.reports_dir = (
            Path(__file__).resolve().parent.parent / "reports"
        )
        self.reports_dir.mkdir(exist_ok=True)

    def generate_report(self, evaluation_results: dict) -> str:
        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "evaluation": evaluation_results
        }

        report_path = self.reports_dir / "evaluation_report.json"

        with report_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)

        return str(report_path)