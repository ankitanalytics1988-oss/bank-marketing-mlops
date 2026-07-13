from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bank_marketing.data.preprocess import create_gold_dataset, preprocess_bank_marketing_data


def test_preprocess_bank_marketing_data(tmp_path):
    df = pd.DataFrame(
        {
            "age": [30, 30, 45, 50, 52, 60],
            "job": ["admin.", "admin.", "blue-collar", "services", "services", "retired"],
            "marital": ["single", "single", "married", "married", "single", "married"],
            "education": ["university.degree", "university.degree", "high.school", "high.school", "basic.4y", "basic.9y"],
            "default": ["no", "no", "unknown", "no", "no", "unknown"],
            "housing": ["yes", "yes", "no", "yes", "no", "yes"],
            "loan": ["no", "no", "yes", "no", "yes", "no"],
            "contact": ["cellular", "cellular", "telephone", "telephone", "cellular", "telephone"],
            "month": ["may", "may", "jun", "apr", "jun", "jul"],
            "day_of_week": ["mon", "mon", "thu", "fri", "wed", "mon"],
            "duration": [200, 200, 400, 250, 500, 600],
            "campaign": [2, 2, 5, 3, 4, 6],
            "pdays": [999, 999, 10, 999, 15, 999],
            "previous": [0, 0, 1, 0, 1, 0],
            "poutcome": ["nonexistent", "nonexistent", "success", "nonexistent", "success", "failure"],
            "emp.var.rate": [1.1, 1.1, 0.8, 1.0, 0.9, 1.3],
            "cons.price.idx": [93.0, 93.0, 92.5, 92.8, 92.7, 93.1],
            "cons.conf.idx": [-36.0, -36.0, -41.0, -38.0, -39.0, -35.0],
            "euribor3m": [1.2, 1.2, 1.0, 1.1, 1.0, 1.3],
            "nr.employed": [5000.0, 5000.0, 4990.0, 4995.0, 4990.0, 5010.0],
            "y": ["yes", "yes", "no", "yes", "no", "no"],
        }
    )

    output_path = tmp_path / "processed.csv"
    processed = preprocess_bank_marketing_data(df, output_path=output_path)

    assert output_path.exists()
    assert processed.shape[0] == 5
    assert "target" in processed.columns
    assert "duration_log" in processed.columns
    assert "campaign_high" in processed.columns
    assert "pdays_flag" in processed.columns
    assert processed["target"].isin([0, 1]).all()
    assert abs(processed["duration_log"].mean()) < 10


def test_create_gold_dataset(tmp_path):
    df = pd.DataFrame(
        {
            "age": [30, 31, 45, 50, 52, 60, 61, 35],
            "job": ["admin.", "admin.", "blue-collar", "services", "services", "retired", "retired", "management"],
            "marital": ["single", "single", "married", "married", "single", "married", "married", "single"],
            "education": ["university.degree", "university.degree", "high.school", "high.school", "basic.4y", "basic.9y", "basic.9y", "university.degree"],
            "default": ["no", "no", "unknown", "no", "no", "unknown", "no", "no"],
            "housing": ["yes", "yes", "no", "yes", "no", "yes", "yes", "no"],
            "loan": ["no", "no", "yes", "no", "yes", "no", "no", "yes"],
            "contact": ["cellular", "cellular", "telephone", "telephone", "cellular", "telephone", "cellular", "telephone"],
            "month": ["may", "may", "jun", "apr", "jun", "jul", "aug", "may"],
            "day_of_week": ["mon", "mon", "thu", "fri", "wed", "mon", "thu", "tue"],
            "duration": [200, 180, 400, 250, 500, 600, 320, 450],
            "campaign": [2, 2, 5, 3, 4, 6, 3, 2],
            "pdays": [999, 999, 10, 999, 15, 999, 20, 999],
            "previous": [0, 0, 1, 0, 1, 0, 1, 0],
            "poutcome": ["nonexistent", "nonexistent", "success", "nonexistent", "success", "failure", "success", "nonexistent"],
            "emp.var.rate": [1.1, 1.1, 0.8, 1.0, 0.9, 1.3, 1.2, 0.8],
            "cons.price.idx": [93.0, 93.0, 92.5, 92.8, 92.7, 93.1, 93.0, 92.6],
            "cons.conf.idx": [-36.0, -36.0, -41.0, -38.0, -39.0, -35.0, -36.0, -40.0],
            "euribor3m": [1.2, 1.2, 1.0, 1.1, 1.0, 1.3, 1.1, 1.0],
            "nr.employed": [5000.0, 5000.0, 4990.0, 4995.0, 4990.0, 5010.0, 5002.0, 4998.0],
            "y": ["yes", "yes", "no", "yes", "no", "no", "yes", "no"],
        }
    )

    silver = preprocess_bank_marketing_data(df)
    gold_path = tmp_path / "gold.csv"
    gold_df = create_gold_dataset(silver, output_path=gold_path)

    assert gold_path.exists()
    assert "split" in gold_df.columns
    assert set(gold_df["split"].unique()) <= {"train", "test"}
    assert gold_df.shape[0] == silver.shape[0]
    assert gold_df["target"].isin([0, 1]).all()
