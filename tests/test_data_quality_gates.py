from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bank_marketing.models.train import prepare_training_data


def test_prepare_training_data_passes_quality_gates():
    data_path = Path(__file__).resolve().parents[1] / "data" / "bronze" / "bank-additional.csv"
    df = pd.read_csv(data_path)

    X, y = prepare_training_data(df)

    assert X.shape[0] == df.shape[0]
    assert y.shape[0] == df.shape[0]
    assert set(y.unique()) <= {0, 1}
