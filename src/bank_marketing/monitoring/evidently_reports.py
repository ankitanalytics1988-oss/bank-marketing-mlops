"""Generate Evidently drift reports for pipeline artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from bank_marketing.observability import get_observability_settings
from bank_marketing.tracking.lineage import lineage_stage


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BRONZE_PATH = PROJECT_ROOT / "data" / "bronze" / "bank-additional.csv"
SILVER_PATH = PROJECT_ROOT / "data" / "silver" / "bank_additional_processed.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "evidently"


def _write_fallback_report(reference: pd.DataFrame, current: pd.DataFrame, html_path: Path, json_path: Path) -> None:
    numeric_columns = sorted(set(reference.select_dtypes(include=["number"]).columns) & set(current.select_dtypes(include=["number"]).columns))
    summary = {
        "engine": "fallback",
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "numeric_columns": numeric_columns,
        "mean_differences": {
            column: float(current[column].mean() - reference[column].mean())
            for column in numeric_columns
        },
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    html_path.write_text(
        "<html><body><h1>Bank Marketing Drift Report</h1>"
        "<p>Evidently is not installed; fallback summary JSON was generated.</p>"
        f"<pre>{json.dumps(summary, indent=2)}</pre></body></html>",
        encoding="utf-8",
    )


def generate_drift_report(
    reference_path: str | Path = BRONZE_PATH,
    current_path: str | Path = SILVER_PATH,
    output_dir: str | Path = REPORT_DIR,
) -> dict[str, str]:
    """Generate an Evidently HTML report and JSON summary."""
    reference_path = Path(reference_path)
    current_path = Path(current_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference = pd.read_csv(reference_path).select_dtypes(include=["number"])
    current = pd.read_csv(current_path).select_dtypes(include=["number"])
    shared_columns = sorted(set(reference.columns) & set(current.columns))
    reference = reference[shared_columns]
    current = current[shared_columns]

    html_path = output_dir / "data_drift_report.html"
    json_path = output_dir / "data_drift_report.json"

    try:
        try:
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report
        except ModuleNotFoundError:
            from evidently.legacy.metric_preset import DataDriftPreset
            from evidently.legacy.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)
        report.save_html(str(html_path))
        json_path.write_text(report.json(), encoding="utf-8")
        engine = "evidently"
    except Exception:
        _write_fallback_report(reference, current, html_path, json_path)
        engine = "fallback"

    return {"engine": engine, "html_path": str(html_path), "json_path": str(json_path)}


def main() -> None:
    settings = get_observability_settings()
    with lineage_stage("generate_evidently_report", inputs=[BRONZE_PATH, SILVER_PATH], outputs=[settings.evidently_report_dir]):
        result = generate_drift_report(output_dir=settings.evidently_report_dir)
    print(f"saved drift report using {result['engine']}: {result['html_path']}")


if __name__ == "__main__":
    main()
