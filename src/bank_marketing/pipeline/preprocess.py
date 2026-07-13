"""DVC entrypoint for Bronze to Silver/Gold preprocessing."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from bank_marketing.data.preprocess import create_gold_dataset, preprocess_bank_marketing_data
from bank_marketing.tracking.lineage import lineage_stage


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BRONZE_PATH = PROJECT_ROOT / "data" / "bronze" / "bank-additional.csv"
SILVER_PATH = PROJECT_ROOT / "data" / "silver" / "bank_additional_processed.csv"
GOLD_PATH = PROJECT_ROOT / "data" / "gold" / "bank_additional_model_ready.csv"


def main() -> None:
    with lineage_stage("preprocess_data", inputs=[BRONZE_PATH], outputs=[SILVER_PATH, GOLD_PATH]):
        bronze_df = pd.read_csv(BRONZE_PATH)
        silver_df = preprocess_bank_marketing_data(bronze_df, output_path=SILVER_PATH)
        gold_df = create_gold_dataset(silver_df, output_path=GOLD_PATH)
    print(f"saved Silver data: {SILVER_PATH} rows={len(silver_df)}")
    print(f"saved Gold data: {GOLD_PATH} rows={len(gold_df)}")


if __name__ == "__main__":
    main()
