"""FastAPI application for serving model predictions."""

from pathlib import Path
import os
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response
from langfuse import get_client
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from api.schemas import PredictionRequest, PredictionResponse
from bank_marketing.data.preprocess import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS
from bank_marketing.observability import get_observability_settings


MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression.joblib"
REFERENCE_DATA_PATH = PROJECT_ROOT / "data" / "bronze" / "bank-additional.csv"
THRESHOLD = 0.35
LANGFUSE_ENABLED = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))

app = FastAPI(title="Bank Marketing API")
model = joblib.load(MODEL_PATH)

REQUEST_COUNT = Counter(
    "bank_marketing_api_requests_total",
    "Total HTTP requests handled by the Bank Marketing API.",
    ["method", "endpoint", "status_code"],
)
REQUEST_LATENCY = Histogram(
    "bank_marketing_api_request_duration_seconds",
    "HTTP request latency for the Bank Marketing API.",
    ["method", "endpoint"],
)
PREDICTION_COUNT = Counter(
    "bank_marketing_predictions_total",
    "Total predictions produced by the Bank Marketing API.",
    ["prediction"],
)
PREDICTION_PROBABILITY = Histogram(
    "bank_marketing_prediction_probability",
    "Distribution of positive-class prediction probabilities.",
)
MODEL_THRESHOLD = Gauge(
    "bank_marketing_model_threshold",
    "Decision threshold used by the current model.",
)
MODEL_THRESHOLD.set(THRESHOLD)


@app.middleware("http")
async def record_http_metrics(request: Request, call_next):
    endpoint = request.scope.get("route").path if request.scope.get("route") else request.url.path
    start_time = perf_counter()
    response = await call_next(request)
    elapsed = perf_counter() - start_time

    if endpoint != "/metrics":
        REQUEST_COUNT.labels(request.method, endpoint, str(response.status_code)).inc()
        REQUEST_LATENCY.labels(request.method, endpoint).observe(elapsed)

    return response


def _build_inference_preprocessors() -> tuple[StandardScaler, OneHotEncoder, list[str], list[str]]:
    reference_df = pd.read_csv(REFERENCE_DATA_PATH)
    reference_df = _add_engineered_features(reference_df)

    numeric_columns = NUMERIC_COLUMNS + ["duration_log", "campaign_high", "pdays_flag"]
    scaler = StandardScaler()
    scaler.fit(reference_df[numeric_columns])

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(reference_df[CATEGORICAL_COLUMNS])

    model_features = list(getattr(model, "feature_names_in_", []))
    if not model_features:
        model_features = numeric_columns + list(encoder.get_feature_names_out(CATEGORICAL_COLUMNS))

    return scaler, encoder, numeric_columns, model_features


def _add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    prepared = df.copy()
    prepared["duration_log"] = prepared["duration"].clip(lower=1).apply(lambda x: np.log(x))
    prepared["campaign_high"] = (prepared["campaign"] > 3).astype(int)
    prepared["pdays_flag"] = (prepared["pdays"] < 1000).astype(int)

    for column in CATEGORICAL_COLUMNS:
        prepared[column] = prepared[column].astype(str).str.strip().str.lower()

    return prepared


scaler, encoder, numeric_feature_columns, model_feature_columns = _build_inference_preprocessors()


def _transform_request(request: PredictionRequest) -> pd.DataFrame:
    raw_row = pd.DataFrame([request.to_model_row()])
    prepared = _add_engineered_features(raw_row)

    scaled_numeric = scaler.transform(prepared[numeric_feature_columns])
    scaled_numeric_df = pd.DataFrame(scaled_numeric, columns=numeric_feature_columns)

    encoded_categorical = encoder.transform(prepared[CATEGORICAL_COLUMNS])
    encoded_categorical_df = pd.DataFrame(
        encoded_categorical,
        columns=encoder.get_feature_names_out(CATEGORICAL_COLUMNS),
    )

    features = pd.concat([scaled_numeric_df, encoded_categorical_df], axis=1)
    return features.reindex(columns=model_feature_columns, fill_value=0)


def _run_prediction(request: PredictionRequest) -> PredictionResponse:
    features = _transform_request(request)
    probability = float(model.predict_proba(features)[0, 1])
    prediction = int(probability >= THRESHOLD)
    PREDICTION_COUNT.labels(str(prediction)).inc()
    PREDICTION_PROBABILITY.observe(probability)
    return PredictionResponse(prediction=prediction, probability=probability)


def _trace_prediction(request: PredictionRequest) -> PredictionResponse:
    if not LANGFUSE_ENABLED:
        return _run_prediction(request)

    langfuse = get_client()
    request_payload = request.to_model_row()
    with langfuse.start_as_current_observation(
        name="bank_marketing_predict",
        as_type="span",
        input=request_payload,
        metadata={
            "model": MODEL_PATH.name,
            "threshold": THRESHOLD,
            "feature_count": len(model_feature_columns),
        },
    ):
        response = _run_prediction(request)
        langfuse.update_current_span(output=response.model_dump())

    langfuse.flush()
    return response


@app.get("/")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/observability")
def observability_status() -> dict[str, object]:
    settings = get_observability_settings()
    return {
        "openlineage_enabled": settings.openlineage_enabled,
        "openlineage_url": settings.openlineage_url,
        "openlineage_namespace": settings.openlineage_namespace,
        "feast_repo_path": str(settings.feast_repo_path),
        "evidently_report_dir": str(settings.evidently_report_dir),
        "prometheus_metrics_path": "/metrics",
        "prometheus_url": settings.prometheus_url,
        "grafana_url": settings.grafana_url,
    }


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    return _trace_prediction(request)
