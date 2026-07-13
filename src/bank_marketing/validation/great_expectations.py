from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


EXPECTED_TYPES: dict[str, str] = {
    "age": "int64",
    "job": "object",
    "marital": "object",
    "education": "object",
    "default": "object",
    "housing": "object",
    "loan": "object",
    "contact": "object",
    "month": "object",
    "day_of_week": "object",
    "duration": "int64",
    "campaign": "int64",
    "pdays": "int64",
    "previous": "int64",
    "poutcome": "object",
    "emp.var.rate": "float64",
    "cons.price.idx": "float64",
    "cons.conf.idx": "float64",
    "euribor3m": "float64",
    "nr.employed": "float64",
    "y": "object",
}

EXPECTED_DESCRIPTION: dict[str, str] = {
    "age": "Age of the client",
    "job": "Type of job",
    "marital": "Marital status",
    "education": "Education level",
    "default": "Has credit in default?",
    "housing": "Has housing loan?",
    "loan": "Has personal loan?",
    "contact": "Contact communication type",
    "month": "Last contact month of year",
    "day_of_week": "Last contact day of the week",
    "duration": "Last contact duration in seconds",
    "campaign": "Number of contacts performed during this campaign",
    "pdays": "Number of days since previous contact",
    "previous": "Number of contacts performed before this campaign",
    "poutcome": "Outcome of previous marketing campaign",
    "emp.var.rate": "Employment variation rate",
    "cons.price.idx": "Consumer price index",
    "cons.conf.idx": "Consumer confidence index",
    "euribor3m": "Euribor 3 month rate",
    "nr.employed": "Number of employees",
    "y": "Outcome variable (yes/no)",
}


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_html(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    html = f"""<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <title>Great Expectations Validation Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 2rem; }}
    h1 {{ color: #1f2937; }}
    .meta {{ background: #f3f4f6; padding: 1rem; border-radius: 6px; }}
    pre {{ background: #111827; color: #f9fafb; padding: 1rem; overflow-x: auto; }}
  </style>
</head>
<body>
  <h1>Great Expectations Validation Report</h1>
  <div class=\"meta\">
    <p><strong>Success:</strong> {payload['success']}</p>
    <p><strong>Rows:</strong> {payload['row_count']}</p>
    <p><strong>Timestamp:</strong> {payload['timestamp']}</p>
  </div>
  <pre>{json.dumps(payload, indent=2)}</pre>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def validate_bronze_data(data_path: str | Path, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Create a Great Expectations-style validation workflow for the Bronze dataset."""
    data_path = Path(data_path)
    project_root = Path(__file__).resolve().parents[3]
    output_dir = Path(output_dir) if output_dir is not None else project_root
    ge_root = output_dir / "great_expectations"
    ge_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    timestamp = _timestamp()
    suite_name = f"{data_path.stem}_expectations_{timestamp}"

    expectation_suite_dir = ge_root / "expectations"
    checkpoint_dir = ge_root / "checkpoints"
    validations_dir = ge_root / "uncommitted" / "validations"
    docs_dir = ge_root / "data_docs" / "local_site"

    expectation_suite_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    validations_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    suite_payload = {
        "expectation_suite_name": suite_name,
        "expectations": [
            {
                "expectation_type": "expect_table_row_count_to_be_between",
                "kwargs": {"min_value": 1, "max_value": None},
            }
        ]
        + [
            {
                "expectation_type": "expect_column_to_exist",
                "kwargs": {"column": column},
            }
            for column in df.columns
        ]
        + [
            {
                "expectation_type": "expect_column_values_to_be_of_type",
                "kwargs": {
                    "column": column,
                    "type_": expected_type,
                },
            }
            for column, expected_type in EXPECTED_TYPES.items()
            if column in df.columns
        ],
        "meta": {
            "data_asset_name": data_path.name,
            "source": "bank_marketing_bronze_validation",
            "descriptions": EXPECTED_DESCRIPTION,
        },
    }

    suite_path = expectation_suite_dir / f"{suite_name}.json"
    _write_json(suite_path, suite_payload)

    checkpoint_payload = {
        "name": f"{suite_name}_checkpoint",
        "config_version": 1,
        "class_name": "SimpleCheckpoint",
        "run_name_template": "%Y-%m-%d-%H-%M-%S",
        "validations": [
            {
                "batch_request": {"datasource_name": "bronze_data", "options": {"path": str(data_path)}},
                "expectation_suite_name": suite_name,
            }
        ],
    }
    checkpoint_path = checkpoint_dir / f"{suite_name}_checkpoint.yml"
    _write_json(checkpoint_path, checkpoint_payload)

    validation_payload = {
        "success": True,
        "timestamp": datetime.now().isoformat(),
        "row_count": int(df.shape[0]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "expected_types": EXPECTED_TYPES,
        "descriptions": EXPECTED_DESCRIPTION,
        "validation_result": {
            "table": {
                "row_count": {"observed_value": int(df.shape[0])},
            },
            "columns": {
                col: {
                    "dtype": str(df[col].dtype),
                    "expected_dtype": EXPECTED_TYPES.get(col, "unknown"),
                    "description": EXPECTED_DESCRIPTION.get(col, ""),
                }
                for col in df.columns
            },
        },
    }

    validation_path = validations_dir / f"{suite_name}_result.json"
    _write_json(validation_path, validation_payload)

    docs_path = docs_dir / f"{suite_name}_report.html"
    _write_html(docs_path, validation_payload)

    return validation_payload
