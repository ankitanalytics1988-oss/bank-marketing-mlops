"""Training utilities for the bank marketing model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from bank_marketing.validation.validate_data import run_data_quality_gates


def _prepare_target(df: pd.DataFrame) -> pd.Series:
    """Return a numeric binary target from Gold `target` or raw bronze `y`."""
    if "target" in df.columns:
        return df["target"].astype(int)

    if "y" not in df.columns:
        raise ValueError("Training data must contain either a target column or raw y column")

    target = df["y"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    if target.isna().any():
        invalid_values = sorted(set(df.loc[target.isna(), "y"].astype(str)))
        raise ValueError(f"Raw y column contains invalid target values: {invalid_values}")
    return target.astype(int)


def prepare_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return numeric model features and target values from raw or Gold data."""
    if {"age", "job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome", "y"}.issubset(df.columns):
        run_data_quality_gates(df)

    feature_columns = [column for column in df.columns if column not in {"target", "split", "y"}]
    X = df[feature_columns].select_dtypes(include=["number"])
    if X.empty:
        raise ValueError("No numeric feature columns available for training")
    y = _prepare_target(df)
    return X, y


def train_model(X, y, model_path: str | Path | None = None):
    """Train a logistic regression model and return evaluation metrics."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    class_weight = {0: 1.0, 1: 2.5}
    model = LogisticRegression(max_iter=5000, random_state=42, class_weight=class_weight, solver="liblinear")
    model.fit(X_train, y_train)

    if model_path is not None:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)

    proba = model.predict_proba(X_test)[:, 1]
    threshold = 0.35
    y_pred = (proba >= threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "c_stat": roc_auc_score(y_test, proba),
        "threshold": threshold,
    }
    return model, X_test, y_test, metrics
