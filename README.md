# Bank Marketing MLOps

End-to-end MLOps project for the UCI Bank Marketing additional dataset. The project includes data validation, feature preparation, model training utilities, incremental model updates, MLflow tracking helpers, OpenLineage/Marquez lineage, Feast feature store configuration, Evidently drift reports, Prometheus/Grafana API monitoring, a FastAPI inference service, DVC pipeline metadata, Docker support, and GitHub Actions CI.

## Project Structure

- `data/bronze/`: source Bank Marketing dataset and DVC metadata
- `data/silver/`: processed feature table
- `data/gold/`: model-ready table with train/test split labels
- `src/bank_marketing/`: data, validation, model, and tracking code
- `api/`: FastAPI prediction service
- `models/`: champion model artifact and summary
- `feature_repo/`: local Feast feature repository
- `reports/evidently/`: generated Evidently drift reports
- `monitoring/`: Prometheus scrape configuration and provisioned Grafana dashboard
- `tests/`: unit and pipeline checks
- `great_expectations/`: generated validation suites, checkpoints, results, and data docs
- `.github/workflows/ci.yml`: GitHub Actions CI workflow

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

On macOS/Linux, activate the environment with `source .venv/bin/activate`.

## Validate

Run the automated tests:

```bash
python -m pytest -q
```

Reproduce the DVC validation stage:

```bash
python -m dvc repro
python -m dvc status
```

The DVC pipeline now runs validation, preprocessing, model training, Feast offline feature generation, and Evidently reporting.

## Target Definition

The model is built to predict whether a customer is likely to accept the bank term-deposit offer.

```text
target = 0 -> customer is not likely to accept
target = 1 -> customer is likely to accept
```

For raw Bank Marketing data, `y="yes"` is mapped to `target=1` and `y="no"` is mapped to `target=0`. The API response `probability` is the estimated probability for `target=1`.

## Incremental Learning

The champion model is trained with `SGDClassifier(loss="log_loss")`, which supports `partial_fit` for incremental updates and still exposes `predict_proba` for the FastAPI service.

Run the full batch training pipeline first:

```bash
python -m dvc repro
```

Then update the saved model with a new labelled CSV batch. The batch can be model-ready data containing `target`, or raw Bank Marketing data containing `y`; feature columns are aligned to the saved model before `partial_fit` is called.

```bash
python -m bank_marketing.models.incremental_update ^
  --model-path models/logistic_regression.joblib ^
  --new-data-path data/new/bank_additional_new_batch.csv ^
  --metrics-path models/incremental_update_metrics.json
```

By default this updates `models/logistic_regression.joblib` in place. To write a separate artifact, add:

```bash
--output-model-path models/logistic_regression_incremental.joblib
```

After changing model code or updating the Dockerized app, rebuild and redeploy the image used by EC2:

```bash
docker build -t bank-marketing-mlops .
```

## OpenLineage and Marquez

OpenLineage events are emitted around pipeline stages. By default they are sent to Marquez at `OPENLINEAGE_URL=http://localhost:5000`, but lineage failures do not block local pipeline execution.

Start Marquez and the API together:

```bash
docker compose up --build
```

This also starts Prometheus and Grafana for API runtime monitoring.

Useful environment variables:

```bash
OPENLINEAGE_ENABLED=true
OPENLINEAGE_URL=http://localhost:5000
OPENLINEAGE_NAMESPACE=bank-marketing-mlops
```

## Feast

The Feast repo is in `feature_repo/`. Generate the local offline feature table:

```bash
python -m bank_marketing.features.build_feature_store
```

After installing dependencies, apply the Feast repo:

```bash
cd feature_repo
feast apply
```

## Evidently

Generate the data drift report:

```bash
python -m bank_marketing.monitoring.evidently_reports
```

Reports are written to `reports/evidently/data_drift_report.html` and `reports/evidently/data_drift_report.json`.

## API

Start the API locally:

```bash
uvicorn api.app:app --reload
```

Observability configuration is exposed at `GET /observability`.
Prometheus metrics are exposed at `GET /metrics`.
Prediction requests are traced to Langfuse when `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST` are set in the environment.

Send a prediction request:

```bash
curl -X POST http://127.0.0.1:8000/predict ^
  -H "Content-Type: application/json" ^
  -d @sample_requests/example_request.json
```

The request schema follows the Bank Marketing additional dataset fields, including `job`, `marital`, `education`, `campaign`, `pdays`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, and `nr.employed`.

## Prometheus and Grafana

The Docker Compose stack includes Prometheus and Grafana:

```bash
docker compose up --build
```

Open the services:

- API: http://localhost:8000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000

Grafana login:

```text
username: admin
password: admin
```

The provisioned dashboard is named `Bank Marketing API Monitoring`. It tracks request rate, latency, server errors, prediction counts, prediction probability, and the model decision threshold.

Prometheus scrapes the FastAPI service at `api:8000/metrics` using `monitoring/prometheus/prometheus.yml`. Grafana loads its Prometheus datasource and dashboard from `monitoring/grafana/provisioning/` and `monitoring/grafana/dashboards/`.

## Docker

```bash
docker build -t bank-marketing-mlops .
docker run -p 8000:8000 bank-marketing-mlops
```

To enable Langfuse tracing from Docker, pass the local environment file:

```bash
docker run --env-file .env -p 8000:8000 bank-marketing-mlops
```

## CI

The GitHub Actions workflow installs dependencies, installs the package, runs `pytest`, reproduces the DVC validation stage, and checks DVC status.
