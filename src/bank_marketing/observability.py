"""Shared observability configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _truthy(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class ObservabilitySettings:
    openlineage_enabled: bool
    openlineage_url: str
    openlineage_namespace: str
    openlineage_producer: str
    feast_repo_path: Path
    evidently_report_dir: Path
    prometheus_url: str
    grafana_url: str


def get_observability_settings() -> ObservabilitySettings:
    """Return observability settings from environment variables."""
    return ObservabilitySettings(
        openlineage_enabled=_truthy(os.getenv("OPENLINEAGE_ENABLED"), default=True),
        openlineage_url=os.getenv("OPENLINEAGE_URL", "http://localhost:5000").rstrip("/"),
        openlineage_namespace=os.getenv("OPENLINEAGE_NAMESPACE", "bank-marketing-mlops"),
        openlineage_producer=os.getenv("OPENLINEAGE_PRODUCER", "https://github.com/local/bank-marketing-mlops"),
        feast_repo_path=PROJECT_ROOT / os.getenv("FEAST_REPO_PATH", "feature_repo"),
        evidently_report_dir=PROJECT_ROOT / os.getenv("EVIDENTLY_REPORT_DIR", "reports/evidently"),
        prometheus_url=os.getenv("PROMETHEUS_URL", "http://localhost:9090").rstrip("/"),
        grafana_url=os.getenv("GRAFANA_URL", "http://localhost:3000").rstrip("/"),
    )
