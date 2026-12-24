import json
import subprocess
import sys
import time
import html
import xml.etree.ElementTree as ET

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

HTML_REPORT = REPORTS / "ai_quality_execution_report.html"
JUNIT_REPORT = REPORTS / "full_run_pytest.xml"

OFFLINE_PATH = REPORTS / "evaluation_report.json"
GEMINI_PATH = REPORTS / "gemini_evaluation_report.json"
JUDGE_PATH = REPORTS / "judge_evaluation_report.json"
JUDGE_DATASET = ROOT / "evaluation" / "judge_test_dataset.json"


def load_json(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def esc(value):
    if value is None:
        return "N/A"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, indent=2)
    return html.escape(str(value))


def number(value, digits=2):
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except (ValueError, TypeError):
        return str(value)


def percent(value):
    if value is None:
        return "N/A"
    return f"{float(value) * 100:.1f}%"


def badge(status):
    status = str(status or "UNKNOWN").upper()
    css = {
        "PASS": "pass", "PASSED": "pass", "COMPLETED": "pass",
        "MATCH": "pass", "FAIL": "fail", "FAILED": "fail",
        "ERROR": "fail", "EXECUTION_ERROR": "fail",
        "MISMATCH": "fail", "UNCERTAIN": "warn",
        "SKIPPED": "warn", "NOT_EXECUTED": "muted",
        "NOT_REQUIRED": "muted", "NOT COMPLETED": "warn",
    }.get(status, "muted")
    return f'<span class="badge {css}">{esc(status)}</span>'


def card(label, value, note=""):
    return (
        '<div class="kpi">'
        f'<div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-value">{esc(value)}</div>'
        f'<div class="kpi-note">{esc(note)}</div>'
        '</div>'
    )


def run_stage(name, category, command):
    print(f"\n{'=' * 65}\nRUNNING: {name}\nCATEGORY: {category}")
    print("COMMAND:", " ".join(command))
    started_at = datetime.now(timezone.utc).isoformat()
    timer = time.perf_counter()

    try:
        process = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        duration = round(time.perf_counter() - timer, 3)
        result = {
            "name": name,
            "category": category,
            "command": " ".join(command),
            "started_at": started_at,
            "duration_seconds": duration,
            "return_code": process.returncode,
            "status": "PASSED" if process.returncode == 0 else "FAILED",
            "stdout": process.stdout,
            "stderr": process.stderr,
        }
        print(process.stdout)
        if process.stderr:
            print("STDERR:\n", process.stderr)
        print(f"Stage process: {result['status']} ({duration}s)")
        return result
    except Exception as error:
        return {
            "name": name,
            "category": category,
            "command": " ".join(command),
            "started_at": started_at,
            "duration_seconds": round(time.perf_counter() - timer, 3),
            "return_code": None,
            "status": "ERROR",
            "stdout": "",
            "stderr": str(error),
        }


def parse_pytest():
    if not JUNIT_REPORT.exists():
        return {"available": False, "tests": [], "summary": {}}

    try:
        root = ET.parse(JUNIT_REPORT).getroot()
    except (ET.ParseError, OSError):
        return {"available": False, "tests": [], "summary": {}}

    tests = []
    for case in root.iter("testcase"):
        failure = case.find("failure")
        error = case.find("error")
        skipped = case.find("skipped")

        if failure is not None:
            status, detail = "FAILED", failure.text or failure.get("message", "")
        elif error is not None:
            status, detail = "ERROR", error.text or error.get("message", "")
        elif skipped is not None:
            status, detail = "SKIPPED", skipped.text or skipped.get("message", "")
        else:
            status, detail = "PASSED", ""

        tests.append({
            "suite": case.get("classname", ""),
            "name": case.get("name", ""),
            "duration": float(case.get("time", 0) or 0),
            "status": status,
            "detail": detail,
        })

    summary = {
        "total": len(tests),
        "passed": sum(t["status"] == "PASSED" for t in tests),
        "failed": sum(t["status"] == "FAILED" for t in tests),
        "errors": sum(t["status"] == "ERROR" for t in tests),
        "skipped": sum(t["status"] == "SKIPPED" for t in tests),
        "duration": round(sum(t["duration"] for t in tests), 3),
    }
    return {"available": True, "tests": tests, "summary": summary}


def compatible_judge_ids():
    previous = load_json(JUDGE_PATH) or {}
    dataset = load_json(JUDGE_DATASET) or []
    old = {x.get("id"): x for x in previous.get("results", [])}
    reusable = []

    for case in dataset:
        result = old.get(case.get("id"))
        if not result or result.get("actual_status") is None:
            continue
        if (
            result.get("category") == case.get("category")
            and result.get("scenario") == case.get("scenario")
            and result.get("expected_status") == case.get("expected_status")
            and result.get("expected_failure") == case.get("expected_failure")
        ):
            reusable.append(case["id"])
    return reusable


def table(headers, rows):
    head = "".join(f"<th>{esc(x)}</th>" for x in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + head + "</tr></thead><tbody>" + body
        + "</tbody></table></div>"
    )


def render_pytest(data):
    if not data["available"]:
        return '<p class="empty">JUnit test details are unavailable.</p>'

    s = data["summary"]
    kpis = "".join([
        card("Total tests", s["total"]),
        card("Passed", s["passed"]),
        card("Failed", s["failed"]),
        card("Errors", s["errors"]),
        card("Skipped", s["skipped"]),
        card("Test duration", f'{s["duration"]}s'),
    ])

    rows = []
    for t in data["tests"]:
        rows.append([
            esc(t["suite"]), esc(t["name"]), badge(t["status"]),
            f'{t["duration"]:.4f}s', esc(t["detail"][:1200]),
        ])

    return (
        f'<div class="kpis">{kpis}</div>'
        '<div class="toolbar"><input id="pytestSearch" '
        'placeholder="Search test name or suite..." oninput="filterTable('
        '\'pytestTable\', this.value)"></div>'
        + table(
            ["Test suite", "Test", "Result", "Duration", "Failure details"],
            rows
        ).replace("<table>", '<table id="pytestTable">')
    )


def render_offline(report):
    if not report:
        return '<p class="empty">Offline report unavailable.</p>'

    data = report.get("evaluation", report)
    h = data.get("hallucination_metrics", {})
    retrieval = data.get("retrieval_status_counts", {})

    kpis = "".join([
        card("Cases", data.get("total", "N/A")),
        card("Passed", data.get("passed", "N/A")),
        card("Failed", data.get("failed", "N/A")),
        card("Pass rate", f'{number(data.get("pass_rate"))}%'),
        card("Average Precision@K", number(data.get("average_precision_at_k"))),
        card("Average Recall@K", number(data.get("average_recall_at_k"))),
        card("Faithfulness", number(data.get("average_faithfulness"))),
        card("Hallucination F1", number(h.get("f1_score"))),
    ])

    rows = []
    for item in data.get("results", []):
        rows.append([
            esc(item.get("id")),
            badge("PASS" if item.get("passed") else "FAIL"),
            esc(item.get("retrieval_status")),
            number(item.get("precision_at_k")),
            number(item.get("recall_at_k")),
            number(item.get("faithfulness")),
            esc(item.get("hallucination_detected")),
        ])

    retrieval_rows = [
        [esc(key), str(value)] for key, value in retrieval.items()
    ]

    confusion = [
        ["True Positives", str(h.get("true_positive", "N/A"))],
        ["False Positives", str(h.get("false_positive", "N/A"))],
        ["False Negatives", str(h.get("false_negative", "N/A"))],
        ["True Negatives", str(h.get("true_negative", "N/A"))],
        ["Precision", number(h.get("precision"))],
        ["Recall", number(h.get("recall"))],
        ["F1-score", number(h.get("f1_score"))],
    ]

    return (
        f'<div class="kpis">{kpis}</div>'
        '<h3>Retrieval classification</h3>'
        + table(["Classification", "Cases"], retrieval_rows)
         + '<h3>Hallucination detection</h3>'
        + render_confusion_visual(h)
        + table(["Metric", "Value"], confusion)
        + '<h3>Individual cases</h3>'
        + table(
            ["Case", "Result", "Retrieval status", "Precision@K",
             "Recall@K", "Faithfulness", "Hallucination"],
            rows,
        )
        + '<p class="note">Offline evaluation uses the project\'s configured '
        'evaluation logic. It is not a live model execution.</p>'
    )


def render_gemini(report):
    if not report:
        return '<p class="empty">Real Gemini report unavailable.</p>'

    data = report.get("evaluation", report)
    kpis = "".join([
        card("Total cases", data.get("total", "N/A")),
        card("Completed", data.get("completed", "N/A")),
        card("Execution errors", data.get("execution_errors", "N/A")),
        card("Passed", data.get("passed", "N/A")),
        card("Failed", data.get("failed", "N/A")),
        card("Pass rate", f'{number(data.get("pass_rate"))}%',
             "As reported by evaluator; inspect completed/error counts"),
        card("Heuristic faithfulness",
             number(data.get("average_heuristic_faithfulness"))),
        card("LLM Judge executions", data.get("llm_judge_executions", "N/A")),
    ])

    rows = []
    details = []

    for item in data.get("results", []):
        heuristic = item.get("heuristic_evaluation") or {}
        judge = item.get("llm_judge_evaluation") or {}
        rows.append([
            esc(item.get("id")),
            badge(item.get("status")),
            badge(item.get("final_evaluation_status")),
            esc(item.get("evaluation_path")),
            esc(item.get("abstention_detected")),
            number(heuristic.get("faithfulness")),
            esc(judge.get("status")),
            esc(item.get("error", ""))[:500],
        ])

        detail_html = (
            f'<p><strong>Question:</strong> {esc(item.get("question"))}</p>'
            f'<p><strong>Answer:</strong> {esc(item.get("answer"))}</p>'
            f'<p><strong>Context available:</strong> {esc(item.get("has_context"))}</p>'
            f'<p><strong>Evaluation path:</strong> {esc(item.get("evaluation_path"))}</p>'
            f'<p><strong>Abstention:</strong> {esc(item.get("abstention_detected"))}</p>'
            f'<h4>Retrieved context</h4><pre>{esc(item.get("context", []))}</pre>'
            f'<h4>Heuristic evaluation</h4><pre>{esc(heuristic)}</pre>'
            f'<h4>LLM Judge evaluation</h4><pre>{esc(judge)}</pre>'
            f'<h4>Execution error</h4><pre>{esc(item.get("error"))}</pre>'
        )
        details.append(
            f'<details class="case"><summary>{esc(item.get("id"))} — '
            f'{esc(item.get("final_evaluation_status") or item.get("status"))}'
            f'</summary>{detail_html}</details>'
        )

    return (
        f'<div class="kpis">{kpis}</div>'
        + table(
            ["Case", "Execution", "Final evaluation", "Evaluation path",
             "Abstention", "Heuristic faithfulness", "Judge", "Error"],
            rows,
        )
        + '<h3>Scenario details</h3>'
        + "".join(details)
        + '<p class="note">Real Gemini execution uses the configured API. '
        'Pass rate must be interpreted together with completed cases and '
        'execution errors. Heuristic faithfulness is not a semantic '
        'ground-truth measurement.</p>'
    )


def render_judge(report, reused_ids):
    if not report:
        return '<p class="empty">Judge benchmark report unavailable.</p>'

    m = report.get("binary_failure_detection", {})
    results = report.get("results", [])

    kpis = "".join([
        card("Scenarios", report.get("total", "N/A")),
        card("Completed", report.get("completed", "N/A")),
        card("Execution errors", report.get("execution_errors", "N/A")),
        card("Expected matches", report.get("expected_status_matches", "N/A")),
        card("Status accuracy", percent(report.get("status_accuracy"))),
        card("Precision", number(m.get("precision"))),
        card("Recall", number(m.get("recall"))),
        card("F1-score", number(m.get("f1_score"))),
    ])

    matrix = [
        ["True Positives", str(m.get("true_positives", "N/A"))],
        ["False Positives", str(m.get("false_positives", "N/A"))],
        ["False Negatives", str(m.get("false_negatives", "N/A"))],
        ["True Negatives", str(m.get("true_negatives", "N/A"))],
    ]

    categories = []
    for name, values in report.get("category_metrics", {}).items():
        categories.append([
            esc(name), str(values.get("total")),
            str(values.get("completed")), str(values.get("matches")),
            str(values.get("execution_errors")),
            percent(values.get("status_accuracy")),
        ])

    rows = []
    details = []

    for item in results:
        evaluation = item.get("evaluation") or {}
        reused = item.get("id") in reused_ids
        provenance = "REUSED" if reused else "EXECUTED IN THIS RUN"

        rows.append([
            esc(item.get("id")), esc(item.get("category")),
            esc(item.get("expected_status")),
            badge(item.get("actual_status")),
            badge("MATCH" if item.get("expected_match") else "MISMATCH")
            if item.get("actual_status") is not None else badge("NOT COMPLETED"),
            number(evaluation.get("overall_score")),
            badge(provenance),
        ])

        details.append(
            f'<details class="case"><summary>{esc(item.get("id"))} — '
            f'{esc(item.get("scenario"))} — {provenance}</summary>'
            f'<p><strong>Expected status:</strong> {esc(item.get("expected_status"))}</p>'
            f'<p><strong>Actual status:</strong> {esc(item.get("actual_status"))}</p>'
            f'<p><strong>Expected match:</strong> {esc(item.get("expected_match"))}</p>'
            f'<h4>Judge evaluation</h4><pre>{esc(evaluation)}</pre>'
            f'<h4>Error</h4><pre>{esc(item.get("error"))}</pre></details>'
        )

    return (
        f'<div class="kpis">{kpis}</div>'
        f'<p class="note">Reused compatible completed cases: '
        f'<strong>{len(reused_ids)}</strong>. Newly evaluated or previously '
        f'incomplete cases are identified separately in the scenario table.</p>'
        '<h3>Binary failure detection</h3>'
        + render_confusion_visual(m, plural=True)
        + table(["Confusion matrix metric", "Value"], matrix)
        + '<h3>Performance by category</h3>'
        + table(["Category", "Total", "Completed", "Matches",
                 "Execution errors", "Accuracy"], categories)
        + '<h3>Individual scenarios</h3>'
        + table(["ID", "Category", "Expected", "Actual",
                 "Comparison", "Overall score", "Provenance"], rows)
        + '<h3>Scenario details</h3>'
        + "".join(details)
        + '<p class="note">This is a limited designed benchmark, not a '
        'measurement of universal model accuracy. The LLM Judge is itself '
        'model-based and may make classification errors.</p>'
    )


def render_stages(stages):
    rows = []
    for stage in stages:
        rows.append([
            esc(stage["name"]), esc(stage["category"]),
            badge(stage["status"]),
            f'{stage["duration_seconds"]:.3f}s',
            esc(stage.get("return_code")),
        ])
    return table(["Stage", "Category", "Process status", "Duration", "Exit code"], rows)


def render_logs(stages):
    output = []
    for index, stage in enumerate(stages, 1):
        output.append(
            f'<details><summary>{index}. {esc(stage["name"])} — '
            f'{esc(stage["status"])} — {stage["duration_seconds"]:.2f}s'
            f'</summary><p><strong>Command:</strong> {esc(stage["command"])}</p>'
            f'<p><strong>Started:</strong> {esc(stage["started_at"])}</p>'
            f'<h4>Standard output</h4><pre>{esc(stage.get("stdout", "")[-16000:])}</pre>'
            f'<h4>Standard error</h4><pre>{esc(stage.get("stderr", "")[-8000:])}</pre>'
            '</details>'
        )
    return "".join(output)



def render_pipeline(stages):
    descriptions = {
        "Pytest Automated Test Suite": "Software behavior and regression checks",
        "Offline RAG Evaluation": "Local retrieval and answer-quality dataset",
        "Real Gemini RAG Evaluation": "Live model responses through the API",
        "Independent LLM Judge Benchmark": "Expected versus model-judge classifications",
    }
    nodes = []
    for stage in stages:
        state = stage.get("status", "UNKNOWN")
        css = "pipeline-pass" if state == "PASSED" else "pipeline-fail"
        category = "LOCAL" if stage.get("category") == "LOCAL" else "REAL AI"
        nodes.append(
            f'<div class="pipeline-node {css}"><div class="pipeline-top">'
            f'<span>{esc(category)}</span>{badge(state)}</div>'
            f'<h4>{esc(stage.get("name"))}</h4>'
            f'<p>{esc(descriptions.get(stage.get("name"), "Quality execution stage"))}</p>'
            f'<strong>{number(stage.get("duration_seconds"), 2)} s</strong></div>'
        )
    return '<div class="pipeline">' + '<div class="pipeline-arrow">→</div>'.join(nodes) + '</div>'


def render_confusion_visual(metrics, plural=False):
    keys = (("true_positives", "false_positives", "false_negatives", "true_negatives")
            if plural else
            ("true_positive", "false_positive", "false_negative", "true_negative"))
    tp, fp, fn, tn = [metrics.get(key, 0) for key in keys]
    cells = [
        ("True positive", tp, "Correctly detected failure", "matrix-good"),
        ("False positive", fp, "Incorrect failure alert", "matrix-warn"),
        ("False negative", fn, "Missed failure", "matrix-bad"),
        ("True negative", tn, "Correctly identified non-failure", "matrix-good"),
    ]
    return '<div class="matrix-grid">' + "".join(
        f'<div class="matrix-cell {css}"><span>{label}</span>'
        f'<strong>{esc(value)}</strong><small>{description}</small></div>'
        for label, value, description, css in cells
    ) + '</div>'


def render_metric_bars(items):
    output = []
    for label, value, note in items:
        if value is None:
            width, shown, css = 0, "N/A", "bar-neutral"
        else:
            ratio = max(0.0, min(1.0, float(value)))
            width, shown = ratio * 100, percent(ratio)
            css = "bar-good" if ratio >= .85 else ("bar-mid" if ratio >= .65 else "bar-low")
        output.append(
            f'<div class="metric-line"><div class="metric-heading">'
            f'<strong>{esc(label)}</strong><span>{shown}</span></div>'
            f'<div class="metric-track"><span class="{css}" style="width:{width:.1f}%"></span></div>'
            f'<small>{esc(note)}</small></div>'
        )
    return '<div class="metric-bars">' + "".join(output) + '</div>'


def build_html(data):
    stages = data["stages"]
    pytest_data = data["pytest"]
    offline = data["offline"]
    gemini = data["gemini"]
    judge = data["judge"]

    local = [s for s in stages if s["category"] == "LOCAL"]
    real = [s for s in stages if s["category"] == "REAL"]

    local_ok = sum(s["status"] == "PASSED" for s in local)
    real_ok = sum(s["status"] == "PASSED" for s in real)
    stage_errors = sum(s["status"] != "PASSED" for s in stages)

    ps = pytest_data.get("summary", {})
    off = (offline or {}).get("evaluation", offline or {})
    gem = (gemini or {}).get("evaluation", gemini or {})
    jdg = judge or {}

    quality_failures = (
        ps.get("failed", 0) + ps.get("errors", 0)
        + off.get("failed", 0)
        + max(gem.get("failed", 0), gem.get("execution_errors", 0))
        + jdg.get("execution_errors", 0)
    )

    overall = "COMPLETED WITH ISSUES" if stage_errors or quality_failures else "COMPLETED"
    generated = data["generated_at"]

    html_doc = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Quality Execution Report</title>
<style>
:root {
 --bg:#f2f5fa;--surface:#fff;--ink:#17243a;--muted:#66758b;
 --line:#e0e6ef;--navy:#142b4d;--blue:#3768b1;
 --green:#16845b;--red:#bd3d4b;--amber:#a66a12;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
 font:14px/1.55 Inter,system-ui,-apple-system,Segoe UI,Arial,sans-serif}
.hero{background:linear-gradient(120deg,#142b4d,#244d7d);color:#fff;padding:34px 5vw}
.hero-inner,.layout{max-width:1320px;margin:auto}
.hero h1{font-size:30px;margin:0 0 5px}
.hero p{margin:4px 0;color:#d5e1f0}
.layout{padding:25px 22px}
nav{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 20px}
nav a{color:#254c83;text-decoration:none;background:#fff;border:1px solid var(--line);
 padding:8px 12px;border-radius:7px;font-size:12px;font-weight:650}
section{background:var(--surface);border:1px solid var(--line);
 border-radius:12px;padding:23px;margin:0 0 20px;
 box-shadow:0 3px 14px rgba(24,42,70,.035);scroll-margin-top:15px}
h2{font-size:20px;margin:0 0 5px}
h3{font-size:16px;margin:25px 0 10px}
h4{margin:14px 0 5px}
.sub{color:var(--muted);margin:0 0 14px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:11px;margin:17px 0}
.kpi{border:1px solid var(--line);border-radius:9px;padding:14px;min-width:0}
.kpi-label{font-size:11px;color:var(--muted);font-weight:650}
.kpi-value{font-size:25px;font-weight:760;letter-spacing:-.5px;margin:5px 0}
.kpi-note{font-size:11px;color:var(--muted)}
.badge{display:inline-block;padding:3px 8px;border-radius:20px;font-size:10px;
 font-weight:750;white-space:nowrap;letter-spacing:.2px}
.pass{background:#e3f4ec;color:#126a49}
.fail{background:#fde9eb;color:#a52d3a}
.warn{background:#fff1d8;color:#86580d}
.muted{background:#edf0f5;color:#5c687b}
.table-wrap{overflow-x:auto;margin:12px 0}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{text-align:left;vertical-align:top;padding:10px;border-bottom:1px solid var(--line)}
th{background:#f5f7fa;color:#48566b;font-size:11px;white-space:nowrap}
tr:hover td{background:#fafbfd}
.note{padding:13px 15px;background:#f2f6fc;border-left:3px solid var(--blue);
 color:#43536d;border-radius:4px;font-size:12px}
.toolbar{margin:12px 0}
input{border:1px solid var(--line);border-radius:7px;padding:9px 12px;min-width:260px}
details{border:1px solid var(--line);border-radius:8px;padding:11px 13px;margin:9px 0}
summary{cursor:pointer;font-weight:680}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:360px;overflow:auto;
 background:#17243a;color:#e4ecf7;padding:13px;border-radius:7px;font-size:11px}
.empty{color:var(--muted);padding:15px}
.chart-row{display:grid;grid-template-columns:180px 1fr 65px;gap:10px;
 align-items:center;margin:10px 0;font-size:12px}
.bar{height:12px;background:#e8edf5;border-radius:20px;overflow:hidden}
.bar>span{display:block;height:100%;background:#4777bc;border-radius:20px}
.visual-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin:18px 0}
.visual-panel{border:1px solid var(--line);border-radius:11px;padding:16px;background:#fbfcfe}
.pipeline{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:18px 0}
.pipeline-node{border:1px solid var(--line);border-radius:10px;padding:14px;background:#fff;min-width:0}
.pipeline-pass{border-top:4px solid var(--green)}.pipeline-fail{border-top:4px solid var(--red)}
.pipeline-top{display:flex;justify-content:space-between;align-items:center;gap:6px;font-size:10px;color:var(--muted)}
.pipeline-node h4{font-size:13px;line-height:1.35;margin:12px 0 5px}
.pipeline-node p{font-size:11px;color:var(--muted);min-height:34px;margin:0 0 12px}
.pipeline-node>strong{font-size:13px}
.metric-bars{display:grid;gap:14px;margin:16px 0}
.metric-heading{display:flex;justify-content:space-between;gap:10px;font-size:12px;margin-bottom:6px}
.metric-track{height:13px;background:#e9edf3;border-radius:20px;overflow:hidden}
.metric-track span{display:block;height:100%;border-radius:20px}
.bar-good{background:#16845b}.bar-mid{background:#c18a2e}.bar-low{background:#bd3d4b}.bar-neutral{background:#9aa7b8}
.metric-line small{display:block;color:var(--muted);margin-top:4px;font-size:10px}
.matrix-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px;margin:14px 0}
.matrix-cell{padding:14px;border-radius:9px;display:grid;gap:4px}
.matrix-cell span{font-size:11px;font-weight:700}.matrix-cell strong{font-size:27px}
.matrix-cell small{font-size:10px;line-height:1.35}
.matrix-good{background:#e7f4ed;color:#176747}.matrix-warn{background:#fff3dc;color:#81580f}
.matrix-bad{background:#fde9eb;color:#a52d3a}
footer{text-align:center;padding:24px;color:var(--muted);font-size:11px}
@media(max-width:850px){.pipeline{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:650px){.layout{padding:12px}.hero{padding:25px 18px}
 .hero h1{font-size:24px}section{padding:15px}.chart-row{grid-template-columns:110px 1fr 45px}
 .pipeline{grid-template-columns:1fr}}
@media print{body{background:#fff}.layout{max-width:none;padding:0}
 section{box-shadow:none;break-inside:avoid}nav{display:none}
 details{break-inside:avoid}details:not([open])>*:not(summary){display:block}}
</style>
</head>
<body>
<header class="hero"><div class="hero-inner">
<h1>AI Quality Execution Report</h1>
<p>Telco AI QA Lab · Consolidated quality assessment</p>
<p>Generated: __GENERATED__</p>
<p>Duration: __DURATION__ seconds · Overall execution: __OVERALL__</p>
</div></header>
<div class="layout">
<nav>
<a href="#summary">Executive summary</a><a href="#execution">Execution</a>
<a href="#pytest">Pytest</a><a href="#offline">Offline RAG</a>
<a href="#gemini">Real Gemini</a><a href="#judge">LLM Judge</a>
<a href="#diagnostics">Diagnostics</a><a href="#method">Methodology</a>
</nav>

<section id="summary">
<h2>1. Executive Summary</h2>
<p class="sub">A consolidated view of local automation and real AI evaluation.</p>
<div class="kpis">
__SUMMARY_KPIS__
</div>
<p class="note">Process status and quality outcome are different concepts.
A command can finish successfully while its dataset contains failed cases or
API execution errors. Review both the execution overview and quality metrics.</p>
<h3>Quality signal overview</h3>
__QUALITY_BARS__
</section>

<section id="execution">
<h2>2. Execution Overview and Provenance</h2>
<p class="sub">Four stages executed by the full-report orchestrator.</p>
__STAGES__
<h3>Quality workflow</h3>
__PIPELINE__
<h3>Result provenance</h3>
<p><span class="badge pass">CURRENT RUN</span> Results produced by an evaluation
stage in this report execution.</p>
<p><span class="badge warn">REUSED</span> Compatible completed Judge cases reused
from the prior benchmark report to avoid unnecessary API requests.</p>
<p class="note">The Judge benchmark can contain both reused and newly evaluated
cases. The report identifies provenance per scenario. The real Gemini RAG
evaluation is executed during each full run.</p>
</section>

<section id="pytest">
<h2>3. Local Automated Tests — Pytest</h2>
<p class="sub">Unit and automated tests executed in the current run.</p>
__PYTEST__
</section>

<section id="offline">
<h2>4. Offline RAG Evaluation</h2>
<p class="sub">Current run of the local golden dataset evaluator.</p>
__OFFLINE__
</section>

<section id="gemini">
<h2>5. Real AI Testing — Gemini RAG</h2>
<p class="sub">Live model responses evaluated through the configured Gemini API.</p>
__GEMINI__
</section>

<section id="judge">
<h2>6. Independent LLM Judge Benchmark</h2>
<p class="sub">Expected versus actual classifications and binary failure detection.</p>
__JUDGE__
</section>

<section id="diagnostics">
<h2>7. Execution Logs and Diagnostics</h2>
<p class="sub">Command, start time, standard output and standard error.</p>
__LOGS__
</section>

<section id="method">
<h2>8. Methodology, Interpretation and Limitations</h2>
<ul>
<li>Pytest validates software behavior. Tests that use mocks do not represent
live model execution.</li>
<li>Offline RAG evaluation uses the configured local dataset and evaluator.</li>
<li>Real Gemini evaluation depends on API availability, model behavior and quota.</li>
<li>Heuristic grounding uses rule-based and lexical signals; it is not a
complete semantic faithfulness measurement.</li>
<li>The LLM Judge is a model-based evaluator and can make mistakes.</li>
<li>Judge benchmark accuracy applies only to the designed benchmark scenarios,
not to unseen production traffic or universal model accuracy.</li>
<li>Reused benchmark results are identified separately from newly executed cases.</li>
<li>API execution errors are reported separately and must not be interpreted
as successful test outcomes.</li>
</ul>
<p><strong>Report file:</strong> reports/ai_quality_execution_report.html</p>
<p><strong>Generated at:</strong> __GENERATED__</p>
</section>
</div>
<footer>Telco AI QA Lab · AI Quality Engineering · Automated report</footer>
<script>
function filterTable(id,query){
 const q=query.toLowerCase();
 document.querySelectorAll('#'+id+' tbody tr').forEach(row=>{
  row.style.display=row.innerText.toLowerCase().includes(q)?'':'none';
 });
}
</script>
</body></html>
"""

    summary_kpis = "".join([
        card("Local stages", f"{local_ok}/{len(local)} passed"),
        card("Real AI stages", f"{real_ok}/{len(real)} passed"),
        card("Pytest", f'{ps.get("passed", 0)}/{ps.get("total", 0)} passed'),
        card("Offline cases", f'{off.get("passed", 0)}/{off.get("total", 0)} passed'),
        card("Gemini completed", f'{gem.get("completed", 0)}/{gem.get("total", 0)}'),
        card("Judge matches",
             f'{jdg.get("expected_status_matches", 0)}/{jdg.get("completed", 0)}'),
        card("Quality issues", quality_failures),
        card("Total duration", f'{data["duration_seconds"]:.2f}s'),
    ])

    quality_bars = []
    bar_values = [
        ("Pytest pass rate",
         ps.get("passed", 0) / ps["total"] if ps.get("total") else None,
         "Local automated test suite"),
        ("Offline RAG pass rate",
         off.get("passed", 0) / off["total"] if off.get("total") else None,
         "Local golden dataset"),
        ("Gemini pass rate",
         gem.get("passed", 0) / gem.get("completed", 0) if gem.get("completed") else None,
         "Completed live API cases only"),
        ("Judge status accuracy", jdg.get("status_accuracy"),
         "Designed benchmark; includes reused completed results"),
    ]
    quality_bars.append(render_metric_bars(bar_values))

    replacements = {
        "__GENERATED__": esc(generated),
        "__DURATION__": number(data["duration_seconds"], 3),
        "__OVERALL__": esc(overall),
        "__SUMMARY_KPIS__": summary_kpis,
        "__QUALITY_BARS__": "".join(quality_bars),
         "__STAGES__": render_stages(stages),
        "__PIPELINE__": render_pipeline(stages),
        "__PYTEST__": render_pytest(pytest_data),
        "__OFFLINE__": render_offline(offline),
        "__GEMINI__": render_gemini(gemini),
        "__JUDGE__": render_judge(judge, data["judge_reused_ids"]),
        "__LOGS__": render_logs(stages),
    }

    for key, value in replacements.items():
        html_doc = html_doc.replace(key, value)

    HTML_REPORT.write_text(html_doc, encoding="utf-8")


def main():
    started = time.perf_counter()
    generated_at = datetime.now(timezone.utc).isoformat()

    # Capture compatible Judge results before running the benchmark.
    reused_ids = compatible_judge_ids()

    print("\n" + "#" * 65)
    print("TELCO AI QA LAB — FULL QUALITY EXECUTION")
    print("Local automated tests and real AI evaluations will run.")
    print("Gemini API calls may consume quota.")
    print("The HTML report will be generated even if a stage fails.")
    print("#" * 65)

    stages = []

    stages.append(run_stage(
        "Pytest Automated Test Suite", "LOCAL",
        [sys.executable, "-m", "pytest", "-v",
         f"--junitxml={JUNIT_REPORT}"],
    ))

    stages.append(run_stage(
        "Offline RAG Evaluation", "LOCAL",
        [sys.executable, "-m", "evaluation.run_evaluation"],
    ))

    stages.append(run_stage(
        "Real Gemini RAG Evaluation", "REAL",
        [sys.executable, "-m", "evaluation.run_real_evaluation"],
    ))

    stages.append(run_stage(
        "Independent LLM Judge Benchmark", "REAL",
        [sys.executable, "-m", "evaluation.run_judge_evaluation"],
    ))

    data = {
        "generated_at": generated_at,
        "duration_seconds": round(time.perf_counter() - started, 3),
        "stages": stages,
        "pytest": parse_pytest(),
        "offline": load_json(OFFLINE_PATH),
        "gemini": load_json(GEMINI_PATH),
        "judge": load_json(JUDGE_PATH),
        "judge_reused_ids": reused_ids,
    }

    build_html(data)

    print("\n" + "#" * 65)
    print("FULL QUALITY EXECUTION FINISHED")
    for stage in stages:
        print(f'{stage["name"]}: {stage["status"]}')
    print(f"\nHTML report: {HTML_REPORT}")
    print(f'Total duration: {data["duration_seconds"]} seconds')
    print("#" * 65)

    if any(stage["status"] != "PASSED" for stage in stages):
        print("WARNING: One or more execution processes failed.")
    print("Review quality outcomes and execution errors in the HTML report.")


if __name__ == "__main__":
    main()