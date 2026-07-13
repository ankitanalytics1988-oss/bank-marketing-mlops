from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bank_marketing.validation.great_expectations import validate_bronze_data


def test_validate_bronze_data_creates_expectation_suite(tmp_path):
    data_path = Path(__file__).resolve().parents[1] / "data" / "bronze" / "bank-additional.csv"

    result = validate_bronze_data(data_path=data_path, output_dir=tmp_path)

    assert result["success"] is True
    assert result["row_count"] > 0

    expectations_dir = tmp_path / "great_expectations" / "expectations"
    checkpoint_dir = tmp_path / "great_expectations" / "checkpoints"
    validations_dir = tmp_path / "great_expectations" / "uncommitted" / "validations"
    docs_dir = tmp_path / "great_expectations" / "data_docs" / "local_site"

    assert expectations_dir.exists()
    assert checkpoint_dir.exists()
    assert validations_dir.exists()
    assert docs_dir.exists()

    suite_files = list(expectations_dir.glob("*.json"))
    assert suite_files
    assert any(path.name.startswith("bank-additional_expectations_") for path in suite_files)

    checkpoint_files = list(checkpoint_dir.glob("*.yml")) + list(checkpoint_dir.glob("*.yaml"))
    assert checkpoint_files

    validation_files = list(validations_dir.glob("*.json"))
    assert validation_files

    docs_files = list(docs_dir.glob("*.html"))
    assert docs_files
