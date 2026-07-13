"""Data preprocessing utilities for the bank marketing pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL_COLUMNS = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]
NUMERIC_COLUMNS = [
    "age",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the dataset."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def preprocess_bank_marketing_data(df: pd.DataFrame, output_path: str | Path | None = None) -> pd.DataFrame:
    """Create logistic-regression-friendly features, scale them, and save the Silver dataset."""
    cleaned = clean_dataset(df)

    cleaned["target"] = cleaned["y"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    cleaned["duration_log"] = cleaned["duration"].clip(lower=1).apply(lambda x: np.log(x))
    cleaned["campaign_high"] = (cleaned["campaign"] > 3).astype(int)
    cleaned["pdays_flag"] = (cleaned["pdays"] < 1000).astype(int)

    for column in CATEGORICAL_COLUMNS:
        cleaned[column] = cleaned[column].astype(str).str.strip().str.lower()

    feature_frame = cleaned[NUMERIC_COLUMNS + ["duration_log", "campaign_high", "pdays_flag"] + CATEGORICAL_COLUMNS].copy()
    feature_frame = feature_frame.fillna(0)

    numeric_frame = feature_frame[NUMERIC_COLUMNS + ["duration_log", "campaign_high", "pdays_flag"]]
    scaler = StandardScaler()
    scaled_numeric = scaler.fit_transform(numeric_frame)
    scaled_numeric_df = pd.DataFrame(scaled_numeric, columns=numeric_frame.columns, index=feature_frame.index)

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoded_categorical = encoder.fit_transform(feature_frame[CATEGORICAL_COLUMNS])
    encoded_categorical_df = pd.DataFrame(
        encoded_categorical,
        columns=encoder.get_feature_names_out(CATEGORICAL_COLUMNS),
        index=feature_frame.index,
    )

    processed = pd.concat([scaled_numeric_df, encoded_categorical_df], axis=1)
    processed["target"] = cleaned["target"].values

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        processed.to_csv(output_path, index=False)

    return processed


def create_gold_dataset(silver_df: pd.DataFrame, output_path: str | Path | None = None) -> pd.DataFrame:
    """Create a model-ready Gold table with train/test split identifiers."""
    gold_df = silver_df.copy()
    gold_df = gold_df.reset_index(drop=True)

    if "target" not in gold_df.columns:
        raise ValueError("Silver data must contain a target column")

    train_idx, test_idx = train_test_split(
        gold_df.index,
        test_size=0.2,
        random_state=42,
        stratify=gold_df["target"],
    )
    gold_df["split"] = "test"
    gold_df.loc[train_idx, "split"] = "train"

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        gold_df.to_csv(output_path, index=False)

    return gold_df
