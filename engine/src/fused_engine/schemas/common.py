"""Shared Pydantic V2 base model, JSON coercers, and system/job envelope DTOs."""

from __future__ import annotations

import contextlib
import math
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Generic, TypeVar
from uuid import UUID

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue, WithJsonSchema

from fused_engine import __version__
from fused_engine.storage.protocols import JobContext as JobContext

T = TypeVar("T")


def _unwrap_item(val: object) -> object:
    item_fn = getattr(val, "item", None)
    if not callable(item_fn):
        return val
    with contextlib.suppress(TypeError, ValueError):
        return item_fn()
    return val


def _coerce_float_or_decimal(val: float | Decimal) -> object:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    return float(val) if val.is_finite() else None


def _coerce_container_or_item(val: object) -> object:
    if isinstance(val, dict):
        return {str(k): _coerce_scalar(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set, frozenset)):
        return [_coerce_scalar(item) for item in val]
    unwrapped = _unwrap_item(val)
    return _coerce_scalar(unwrapped) if unwrapped is not val else val


def _coerce_scalar(val: object) -> object:
    if val is None or isinstance(val, (str, int)):
        return val
    if isinstance(val, (float, Decimal)):
        return _coerce_float_or_decimal(val)
    if isinstance(val, (datetime, date, time)):
        return val.isoformat()
    if isinstance(val, (Path, UUID)):
        return str(val)
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val).decode("utf-8", errors="replace")
    return _coerce_container_or_item(val)


CoercedJsonValue = Annotated[JsonValue, BeforeValidator(_coerce_scalar), WithJsonSchema({})]
StrictJsonValue = Annotated[JsonValue, WithJsonSchema({})]


class FuseBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, validate_assignment=True, allow_inf_nan=False)


class ProblemDetails(FuseBaseModel):
    type: str = "about:blank"
    title: str
    status: int
    detail: str | None = None
    instance: str | None = None
    remediation: str = "Check the request parameters and try again."
    code: str = "FUSE_ERROR"
    request_id: str | None = None
    job_id: str | None = None
    context: dict[str, CoercedJsonValue] = Field(default_factory=dict)


class DiagnosticsSnapshotResponse(FuseBaseModel):
    generated_at: str
    versions: dict[str, str]
    resources: dict[str, CoercedJsonValue]
    project: dict[str, CoercedJsonValue] | None = None
    recent_jobs: list[dict[str, CoercedJsonValue]] = Field(default_factory=list)
    recent_sql_traces: list[dict[str, CoercedJsonValue]] = Field(default_factory=list)
    recent_job_logs: dict[str, list[str]] = Field(default_factory=dict)


class PagedResponse(FuseBaseModel, Generic[T]):
    rows: list[T]
    total: int
    next_offset: int | None = None


class HealthResponse(FuseBaseModel):
    status: str = "ok"
    version: str = __version__


class SystemInfoResponse(FuseBaseModel):
    version: str
    ram_total_bytes: int
    ram_available_bytes: int
    duckdb_memory_limit_bytes: int
    threads: int
    is_low_memory: bool
    cpu_percent: float | None = None
    ram_used_bytes: int | None = None
    duckdb_memory_usage_bytes: int | None = None
    disk_free_bytes: int | None = None
    pid: int | None = None
    calibration: dict[str, CoercedJsonValue] | None = None


class JobResponse(FuseBaseModel):
    id: str
    kind: str
    params: dict[str, CoercedJsonValue]
    status: str
    progress: float
    eta_s: int | None = None
    error: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class JobSubmitResponse(FuseBaseModel):
    job_id: str
    message: str = "Job queued"


class JobCancelResponse(FuseBaseModel):
    job_id: str
    status: str
    message: str
    cancelled: bool


class JobResumeResponse(FuseBaseModel):
    job_id: str
    message: str = "Job resumed and queued"


class JobEventEnvelope(FuseBaseModel):
    event_type: str
    job_id: str | None = None
    kind: str | None = None
    progress: float | None = Field(default=None, ge=0.0, le=1.0)
    step: str | None = None
    message: str | None = None
    error: str | None = None
    timestamp: str
    units_done: int | None = None
    units_total: int | None = None
    eta_s: float | None = None
    rows_out: int | None = None
    chunk_key: str | None = None
    status: str | None = None
    row_count: int | None = None
    duration_ms: float | None = None
    params: dict[str, CoercedJsonValue] | None = None
    interrupted_jobs: list[str] | None = None
    available_bytes: int | None = None
    threshold_bytes: int | None = None
    data: dict[str, CoercedJsonValue] = Field(default_factory=dict)
