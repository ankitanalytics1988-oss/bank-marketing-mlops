"""OpenLineage helpers for local pipeline stages and Marquez."""

from __future__ import annotations

import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from urllib import request

from bank_marketing.observability import get_observability_settings


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dataset(path: str | Path, namespace: str) -> dict[str, str]:
    resolved = Path(path)
    return {"namespace": namespace, "name": resolved.as_posix()}


def _event(stage_name: str, event_type: str, run_id: str, inputs: list[str | Path], outputs: list[str | Path]) -> dict:
    settings = get_observability_settings()
    return {
        "eventType": event_type,
        "eventTime": _now(),
        "run": {"runId": run_id},
        "job": {"namespace": settings.openlineage_namespace, "name": stage_name},
        "inputs": [_dataset(path, settings.openlineage_namespace) for path in inputs],
        "outputs": [_dataset(path, settings.openlineage_namespace) for path in outputs],
        "producer": settings.openlineage_producer,
    }


def emit_lineage_event(stage_name: str, event_type: str, run_id: str, inputs: list[str | Path], outputs: list[str | Path]) -> bool:
    """Emit one OpenLineage event to Marquez.

    Returns False when lineage is disabled or Marquez is unavailable so pipeline
    execution is not blocked by observability infrastructure.
    """
    settings = get_observability_settings()
    if not settings.openlineage_enabled:
        return False

    payload = json.dumps(_event(stage_name, event_type, run_id, inputs, outputs)).encode("utf-8")
    target = f"{settings.openlineage_url}/api/v1/lineage"
    try:
        req = request.Request(target, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with request.urlopen(req, timeout=5) as response:
            return 200 <= response.status < 300
    except Exception:
        return False


@contextmanager
def lineage_stage(stage_name: str, inputs: list[str | Path] | None = None, outputs: list[str | Path] | None = None) -> Iterator[str]:
    """Emit START/COMPLETE/FAIL OpenLineage events around a pipeline stage."""
    run_id = str(uuid.uuid4())
    stage_inputs = inputs or []
    stage_outputs = outputs or []
    emit_lineage_event(stage_name, "START", run_id, stage_inputs, stage_outputs)
    try:
        yield run_id
    except Exception:
        emit_lineage_event(stage_name, "FAIL", run_id, stage_inputs, stage_outputs)
        raise
    else:
        emit_lineage_event(stage_name, "COMPLETE", run_id, stage_inputs, stage_outputs)
