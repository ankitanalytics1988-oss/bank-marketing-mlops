"""Build local Feast offline feature data from the Gold dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bank_marketing.observability import get_observability_settings
from bank_marketing.tracking.lineage import lineage_stage


PROJECT_ROOT = Path(__file__).resolve().parents[3]
GOLD_PATH = PROJECT_ROOT / "data" / "gold" / "bank_additional_model_ready.csv"
FEAST_FEATURE_PATH = PROJECT_ROOT / "feature_repo" / "data" / "bank_marketing_features.parquet"


def build_offline_feature_table(input_path: str | Path = GOLD_PATH, output_path: str | Path = FEAST_FEATURE_PATH) -> pd.DataFrame:
    """Create Feast-compatible offline feature data with entity and timestamp columns."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    gold_df = pd.read_csv(input_path)
    feature_df = gold_df.copy().reset_index(drop=True)
    feature_df = feature_df.rename(columns={column: column.replace(".", "_") for column in feature_df.columns})
    feature_df.insert(0, "bank_client_id", feature_df.index.astype("int64"))
    feature_df["event_timestamp"] = pd.Timestamp.utcnow().floor("s")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_parquet(output_path, index=False)
    return feature_df


def main() -> None:
    settings = get_observability_settings()
    with lineage_stage("build_feast_features", inputs=[GOLD_PATH], outputs=[FEAST_FEATURE_PATH, settings.feast_repo_path]):
        feature_df = build_offline_feature_table()
    print(f"saved Feast offline feature table: {FEAST_FEATURE_PATH} rows={len(feature_df)} columns={len(feature_df.columns)}")


if __name__ == "__main__":
    main()
