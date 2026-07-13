from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bank_marketing.tracking.mlflow_utils import log_experiment, save_champion_summary


def test_mlflow_logging_and_summary(tmp_path):
    model = object()
    run_id = log_experiment(
        run_name="test-run",
        params={"threshold": 0.35},
        metrics={"recall": 0.8, "accuracy": 0.9},
        model=model,
        artifact_path=tmp_path / "model.txt",
    )

    assert run_id
    summary_path = tmp_path / "champion.json"
    save_champion_summary({"run_id": run_id, "metrics": {"recall": 0.8}}, summary_path)
    assert summary_path.exists()
