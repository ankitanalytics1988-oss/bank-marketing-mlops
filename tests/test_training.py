from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bank_marketing.models.train import prepare_training_data, train_model


def test_training_pipeline_outputs_metrics(tmp_path):
    df = pd.DataFrame(
        {
            "age": [30, 35, 40, 45, 50, 55, 60, 65],
            "job": ["admin.", "admin.", "blue-collar", "services", "services", "retired", "retired", "management"],
            "marital": ["single", "single", "married", "married", "single", "married", "married", "single"],
            "education": ["university.degree", "university.degree", "high.school", "high.school", "basic.4y", "basic.9y", "basic.9y", "university.degree"],
            "default": ["no", "no", "unknown", "no", "no", "unknown", "no", "no"],
            "housing": ["yes", "yes", "no", "yes", "no", "yes", "yes", "no"],
            "loan": ["no", "no", "yes", "no", "yes", "no", "no", "yes"],
            "contact": ["cellular", "cellular", "telephone", "telephone", "cellular", "telephone", "cellular", "telephone"],
            "month": ["may", "may", "jun", "apr", "jun", "jul", "aug", "may"],
            "day_of_week": ["mon", "mon", "thu", "fri", "wed", "mon", "thu", "tue"],
            "duration": [100, 150, 200, 250, 300, 350, 400, 450],
            "campaign": [1, 2, 2, 3, 3, 4, 4, 5],
            "pdays": [999, 999, 10, 20, 15, 999, 30, 10],
            "previous": [0, 0, 1, 1, 0, 1, 0, 1],
            "poutcome": ["nonexistent", "nonexistent", "success", "nonexistent", "success", "failure", "success", "nonexistent"],
            "emp.var.rate": [1.1, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
            "cons.price.idx": [93.0, 93.2, 92.8, 92.5, 92.6, 92.3, 92.0, 91.8],
            "cons.conf.idx": [-36.0, -35.0, -34.0, -33.0, -32.0, -31.0, -30.0, -29.0],
            "euribor3m": [1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
            "nr.employed": [5000.0, 5001.0, 4998.0, 4996.0, 4994.0, 4992.0, 4990.0, 4988.0],
            "y": ["no", "yes", "no", "yes", "no", "yes", "no", "yes"],
            "target": [0, 1, 0, 1, 0, 1, 0, 1],
            "split": ["train", "train", "train", "train", "test", "test", "test", "test"],
        }
    )

    X, y = prepare_training_data(df)
    model, _, _, metrics = train_model(X, y, model_path=tmp_path / "model.joblib")

    assert model is not None
    assert set(metrics) >= {"accuracy", "precision", "recall", "f1", "roc_auc", "c_stat"}
    assert 0 <= metrics["accuracy"] <= 1


def test_target_one_means_customer_likely_to_accept():
    df = pd.DataFrame(
        {
            "duration": [100, 300],
            "campaign": [1, 2],
            "y": ["no", "yes"],
        }
    )

    _, y = prepare_training_data(df)

    assert y.tolist() == [0, 1]
