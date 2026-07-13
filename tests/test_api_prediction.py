from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from api.app import health_check, metrics, observability_status, predict
from api.schemas import PredictionRequest


def test_api_predict_uses_full_bank_additional_schema():
    request_payload = json.loads(
        (Path(__file__).resolve().parents[1] / "sample_requests" / "example_request.json").read_text(
            encoding="utf-8"
        )
    )

    response = predict(PredictionRequest(**request_payload))

    assert health_check() == {"status": "ok"}
    assert observability_status()["openlineage_namespace"] == "bank-marketing-mlops"
    assert observability_status()["prometheus_metrics_path"] == "/metrics"
    assert response.prediction in {0, 1}
    assert 0 <= response.probability <= 1


def test_api_exposes_prometheus_metrics():
    response = metrics()
    body = response.body.decode("utf-8")

    assert response.media_type.startswith("text/plain")
    assert "bank_marketing_model_threshold" in body
