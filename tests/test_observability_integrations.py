from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bank_marketing.features.build_feature_store import build_offline_feature_table
from bank_marketing.monitoring.evidently_reports import generate_drift_report
from bank_marketing.tracking.lineage import emit_lineage_event, lineage_stage


def test_openlineage_emitter_does_not_block_when_disabled(monkeypatch):
    monkeypatch.setenv("OPENLINEAGE_ENABLED", "false")

    emitted = emit_lineage_event("unit_test_stage", "START", "run-1", ["input.csv"], ["output.csv"])
    with lineage_stage("unit_test_stage", inputs=["input.csv"], outputs=["output.csv"]):
        pass

    assert emitted is False


def test_build_offline_feature_table_creates_feast_data(tmp_path):
    gold_path = tmp_path / "gold.csv"
    output_path = tmp_path / "bank_marketing_features.parquet"
    pd.DataFrame(
        {
            "age": [0.1, 0.2],
            "emp.var.rate": [1.0, 2.0],
            "cons.price.idx": [93.0, 94.0],
            "cons.conf.idx": [-36.0, -35.0],
            "nr.employed": [5000.0, 5001.0],
            "target": [0, 1],
            "split": ["train", "test"],
        }
    ).to_csv(gold_path, index=False)

    feature_df = build_offline_feature_table(gold_path, output_path)

    assert output_path.exists()
    assert "bank_client_id" in feature_df.columns
    assert "event_timestamp" in feature_df.columns
    assert "emp_var_rate" in feature_df.columns


def test_generate_drift_report_writes_artifacts(tmp_path):
    reference_path = tmp_path / "reference.csv"
    current_path = tmp_path / "current.csv"
    report_dir = tmp_path / "reports"
    pd.DataFrame({"age": [30, 40, 50], "duration": [100, 200, 300], "job": ["admin.", "retired", "services"]}).to_csv(reference_path, index=False)
    pd.DataFrame({"age": [31, 42, 55], "duration": [110, 220, 330], "job": ["admin.", "retired", "services"]}).to_csv(current_path, index=False)

    result = generate_drift_report(reference_path, current_path, report_dir)

    assert Path(result["html_path"]).exists()
    assert Path(result["json_path"]).exists()
