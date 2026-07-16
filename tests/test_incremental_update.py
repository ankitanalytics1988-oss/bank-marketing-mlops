from pathlib import Path
import sys

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bank_marketing.models.incremental_update import update_model, update_model_from_files
from bank_marketing.models.train import prepare_training_data, train_model


def _model_ready_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [30, 35, 40, 45, 50, 55, 60, 65, 32, 48, 52, 58],
            "duration": [100, 150, 200, 250, 300, 350, 400, 450, 180, 240, 320, 380],
            "campaign": [1, 2, 2, 3, 3, 4, 4, 5, 1, 2, 3, 4],
            "pdays": [999, 999, 10, 20, 15, 999, 30, 10, 999, 8, 999, 25],
            "previous": [0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "emp.var.rate": [1.1, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 1.0, 0.9, 0.8, 0.7],
            "cons.price.idx": [93.0, 93.2, 92.8, 92.5, 92.6, 92.3, 92.0, 91.8, 93.1, 92.7, 92.4, 92.1],
            "cons.conf.idx": [-36.0, -35.0, -34.0, -33.0, -32.0, -31.0, -30.0, -29.0, -35.5, -33.5, -31.5, -30.5],
            "euribor3m": [1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 1.1, 0.9, 0.8, 0.6],
            "nr.employed": [5000.0, 5001.0, 4998.0, 4996.0, 4994.0, 4992.0, 4990.0, 4988.0, 5000.5, 4997.0, 4993.0, 4989.0],
            "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )


def test_update_model_uses_partial_fit_and_keeps_probabilities():
    df = _model_ready_frame()
    X, y = prepare_training_data(df.iloc[:8])
    model, _, _, _ = train_model(X, y)

    updated_model, metrics = update_model(model, df.iloc[8:])
    X_updated, _ = prepare_training_data(df.iloc[8:])
    probabilities = updated_model.predict_proba(X_updated)[:, 1]

    assert hasattr(updated_model, "partial_fit")
    assert set(metrics) >= {"accuracy", "precision", "recall", "f1", "roc_auc", "threshold"}
    assert len(probabilities) == 4
    assert all(0 <= probability <= 1 for probability in probabilities)


def test_update_model_from_files_persists_updated_artifacts(tmp_path):
    df = _model_ready_frame()
    X, y = prepare_training_data(df.iloc[:8])
    model_path = tmp_path / "model.joblib"
    train_model(X, y, model_path=model_path)

    new_data_path = tmp_path / "new_batch.csv"
    output_model_path = tmp_path / "updated_model.joblib"
    metrics_path = tmp_path / "metrics.json"
    df.iloc[8:].to_csv(new_data_path, index=False)

    update_model_from_files(model_path, new_data_path, output_model_path, metrics_path)
    reloaded_model = joblib.load(output_model_path)

    assert output_model_path.exists()
    assert metrics_path.exists()
    assert hasattr(reloaded_model, "partial_fit")
