"""DVC entrypoint for model training."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from bank_marketing.models.train import prepare_training_data, train_model
from bank_marketing.tracking.mlflow_utils import log_experiment
from bank_marketing.tracking.lineage import lineage_stage


PROJECT_ROOT = Path(__file__).resolve().parents[3]
GOLD_PATH = PROJECT_ROOT / "data" / "gold" / "bank_additional_model_ready.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression.joblib"
SUMMARY_PATH = PROJECT_ROOT / "models" / "champion_summary.json"


def main() -> None:
    with lineage_stage("train_model", inputs=[GOLD_PATH], outputs=[MODEL_PATH, SUMMARY_PATH]):
        gold_df = pd.read_csv(GOLD_PATH)
        X, y = prepare_training_data(gold_df)
        model, _, _, metrics = train_model(X, y, model_path=MODEL_PATH)
        run_id = log_experiment(
            run_name="dvc-train",
            params={"model_type": "sgd_log_loss_incremental", "threshold": metrics["threshold"]},
            metrics={key: float(value) for key, value in metrics.items()},
            model=model,
            artifact_path=MODEL_PATH,
        )
        SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY_PATH.write_text(
            json.dumps({"run_id": run_id, "metrics": metrics, "model_path": str(MODEL_PATH)}, indent=2),
            encoding="utf-8",
        )
    print(f"saved model: {MODEL_PATH}")
    print(f"saved champion summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
