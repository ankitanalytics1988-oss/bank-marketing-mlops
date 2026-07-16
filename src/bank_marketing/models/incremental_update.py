"""Incremental model update utilities for new labelled Bank Marketing data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from bank_marketing.models.train import prepare_training_data


DEFAULT_CLASSES = np.array([0, 1])
DEFAULT_THRESHOLD = 0.35
DEFAULT_CLASS_WEIGHT = {0: 1.0, 1: 2.5}


def _align_features(model, X: pd.DataFrame) -> pd.DataFrame:
    """Match incoming columns to the feature order used by the saved model."""
    feature_names = list(getattr(model, "feature_names_in_", []))
    if not feature_names:
        return X
    return X.reindex(columns=feature_names, fill_value=0)


def _sample_weight(y: pd.Series) -> np.ndarray:
    return y.map(DEFAULT_CLASS_WEIGHT).fillna(1.0).to_numpy()


def evaluate_updated_model(model, X: pd.DataFrame, y: pd.Series, threshold: float = DEFAULT_THRESHOLD) -> dict[str, float]:
    """Return standard metrics for an updated probabilistic classifier."""
    if X.empty:
        raise ValueError("Evaluation data must include at least one numeric feature column")

    proba = model.predict_proba(X)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "threshold": threshold,
    }
    if y.nunique() > 1:
        metrics["roc_auc"] = roc_auc_score(y, proba)
        metrics["c_stat"] = metrics["roc_auc"]
    else:
        metrics["roc_auc"] = 0.0
        metrics["c_stat"] = 0.0
    return metrics


def update_model(model, new_data: pd.DataFrame) -> tuple[object, dict[str, float]]:
    """Incrementally update an existing model with a labelled data batch."""
    if not hasattr(model, "partial_fit"):
        raise TypeError("Saved model does not support incremental learning via partial_fit")

    X_new, y_new = prepare_training_data(new_data)
    X_new = _align_features(model, X_new)
    model.partial_fit(X_new, y_new, classes=DEFAULT_CLASSES, sample_weight=_sample_weight(y_new))
    metrics = evaluate_updated_model(model, X_new, y_new)
    return model, metrics


def update_model_from_files(
    model_path: str | Path,
    new_data_path: str | Path,
    output_model_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
) -> tuple[object, dict[str, float]]:
    """Load a saved model, update it with a labelled CSV batch, and persist outputs."""
    model_path = Path(model_path)
    new_data_path = Path(new_data_path)
    output_model_path = Path(output_model_path) if output_model_path is not None else model_path

    model = joblib.load(model_path)
    new_data = pd.read_csv(new_data_path)
    updated_model, metrics = update_model(model, new_data)

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(updated_model, output_model_path)

    if metrics_path is not None:
        metrics_path = Path(metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return updated_model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally update the Bank Marketing model with labelled CSV data.")
    parser.add_argument("--model-path", default="models/logistic_regression.joblib")
    parser.add_argument("--new-data-path", required=True)
    parser.add_argument("--output-model-path", default=None)
    parser.add_argument("--metrics-path", default="models/incremental_update_metrics.json")
    args = parser.parse_args()

    _, metrics = update_model_from_files(
        model_path=args.model_path,
        new_data_path=args.new_data_path,
        output_model_path=args.output_model_path,
        metrics_path=args.metrics_path,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
