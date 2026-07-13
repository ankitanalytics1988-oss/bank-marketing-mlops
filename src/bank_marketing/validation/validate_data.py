"""Validation helpers for incoming datasets."""

from __future__ import annotations

from typing import Any

import pandas as pd


REQUIRED_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "y",
]

PERMITTED_TARGET_VALUES = {"yes", "no"}
NULL_THRESHOLD = 0.2
MIN_AGE = 18
MAX_AGE = 100
MIN_CAMPAIGN = 1
MAX_CAMPAIGN = 50


def validate_columns(df: pd.DataFrame, required_columns: list[str] | None = None) -> None:
    """Ensure required columns are present."""
    required_columns = required_columns or REQUIRED_COLUMNS
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def validate_target_values(df: pd.DataFrame, target_column: str = "y") -> None:
    """Ensure the target contains only the permitted binary values."""
    if target_column not in df.columns:
        raise ValueError(f"Target column {target_column} is missing")
    normalized_values = {str(value).strip().lower() for value in df[target_column].dropna().astype(str)}
    invalid_values = sorted(normalized_values - PERMITTED_TARGET_VALUES)
    if invalid_values:
        raise ValueError(f"Target contains invalid values: {invalid_values}")


def validate_ranges(df: pd.DataFrame) -> None:
    """Ensure age and campaign counts fall within defensible ranges."""
    if "age" in df.columns:
        age_out_of_range = df[(df["age"] < MIN_AGE) | (df["age"] > MAX_AGE)]
        if not age_out_of_range.empty:
            raise ValueError(f"Age values outside the supported range: {len(age_out_of_range)} rows")
    if "campaign" in df.columns:
        campaign_out_of_range = df[(df["campaign"] < MIN_CAMPAIGN) | (df["campaign"] > MAX_CAMPAIGN)]
        if not campaign_out_of_range.empty:
            raise ValueError(f"Campaign values outside the supported range: {len(campaign_out_of_range)} rows")


def validate_null_thresholds(df: pd.DataFrame, threshold: float = NULL_THRESHOLD) -> None:
    """Ensure null percentages remain below the documented threshold."""
    null_percentages = df.isna().mean() * 100
    excessive = null_percentages[null_percentages > threshold * 100]
    if not excessive.empty:
        high_null_columns = {col: round(float(val), 2) for col, val in excessive.items()}
        raise ValueError(f"Columns exceed null threshold: {high_null_columns}")


def validate_categorical_values(df: pd.DataFrame, categorical_columns: list[str] | None = None) -> dict[str, list[str]]:
    """Report unexpected new categorical values for selected columns."""
    categorical_columns = categorical_columns or ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome"]
    unexpected_values: dict[str, list[str]] = {}
    for column in categorical_columns:
        if column in df.columns:
            known_values = {
                "job": {"admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed", "services", "student", "technician", "unemployed", "unknown"},
                "marital": {"divorced", "married", "single", "unknown"},
                "education": {"basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate", "professional.course", "university.degree", "unknown"},
                "default": {"no", "yes", "unknown"},
                "housing": {"no", "yes", "unknown"},
                "loan": {"no", "yes", "unknown"},
                "contact": {"cellular", "telephone", "unknown"},
                "month": {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"},
                "day_of_week": {"mon", "tue", "wed", "thu", "fri"},
                "poutcome": {"failure", "nonexistent", "success", "unknown"},
            }.get(column, set())
            values = {str(value).strip().lower() for value in df[column].dropna().astype(str)}
            unexpected = sorted(values - known_values)
            if unexpected:
                unexpected_values[column] = unexpected
    return unexpected_values


def run_data_quality_gates(df: pd.DataFrame) -> dict[str, Any]:
    """Run all critical data-quality gates and raise on failures."""
    validate_columns(df)
    validate_target_values(df)
    validate_ranges(df)
    validate_null_thresholds(df)
    unexpected_values = validate_categorical_values(df)
    if unexpected_values:
        raise ValueError(f"Unexpected categorical values found: {unexpected_values}")
    return {
        "status": "passed",
        "row_count": int(df.shape[0]),
        "columns": list(df.columns),
        "unexpected_categorical_values": unexpected_values,
    }
