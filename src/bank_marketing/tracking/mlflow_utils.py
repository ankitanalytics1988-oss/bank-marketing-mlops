"""Utilities for tracking model experiments with MLflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd


def log_experiment(run_name: str, params: dict[str, Any], metrics: dict[str, float], model, artifact_path: str | Path | None = None) -> str:
    """Log a training run to MLflow and return the run ID."""
    mlflow.set_experiment("bank-marketing-logreg")
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if artifact_path is not None:
            artifact_path = Path(artifact_path)
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            if not artifact_path.exists():
                artifact_path.write_text("artifact placeholder", encoding="utf-8")
            mlflow.log_artifact(str(artifact_path))
        try:
            mlflow.sklearn.log_model(model, artifact_path="model")
        except Exception:
            mlflow.log_text(str(model), "model.txt")
        return run.info.run_id


def select_champion(experiment_name: str = "bank-marketing-logreg") -> dict[str, Any]:
    """Select the best MLflow run based on recall and mark it as champion."""
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment {experiment_name} not found")

    runs = client.search_runs([experiment.experiment_id], order_by=["metrics.recall DESC"])
    if not runs:
        raise ValueError("No MLflow runs available")

    best_run = runs[0]
    client.set_tag(best_run.info.run_id, "champion", "true")
    client.set_tag(best_run.info.run_id, "model_type", "logistic_regression")
    return {
        "run_id": best_run.info.run_id,
        "metrics": best_run.data.metrics,
        "params": best_run.data.params,
        "tags": dict(best_run.data.tags),
    }


def save_champion_summary(champion: dict[str, Any], output_path: str | Path) -> None:
    """Persist the selected champion summary as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(champion, indent=2), encoding="utf-8")
