"""Evaluation helpers for model performance."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, classification_report


def evaluate_model(model, X_test, y_test):
    """Return evaluation metrics for the trained model."""
    predictions = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
    }
