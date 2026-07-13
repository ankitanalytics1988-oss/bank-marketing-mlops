from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bank_marketing.validation.great_expectations import validate_bronze_data
from bank_marketing.validation.validate_data import run_data_quality_gates
from bank_marketing.tracking.lineage import lineage_stage
import pandas as pd


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[3]
    data_path = project_root / "data" / "bronze" / "bank-additional.csv"
    outputs = [
        project_root / "great_expectations" / "uncommitted" / "validations",
        project_root / "great_expectations" / "checkpoints",
        project_root / "great_expectations" / "expectations",
        project_root / "great_expectations" / "data_docs" / "local_site",
    ]
    with lineage_stage("validate_data", inputs=[data_path], outputs=outputs):
        df = pd.read_csv(data_path)
        run_data_quality_gates(df)
        validate_bronze_data(data_path=data_path, output_dir=project_root)
