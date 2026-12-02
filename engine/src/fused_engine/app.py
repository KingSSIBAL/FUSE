"""Central FastAPI application entrypoint for FUSE Engine (P-15, A-11, C-20, S-10)."""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from fused_engine import __version__
from fused_engine.api.deps import get_optional_store, set_active_store, verify_token
from fused_engine.api.responses import CustomORJSONResponse
from fused_engine.api.routers import system
from fused_engine.cache import invalidate_cache_sync
from fused_engine.errors import FuseProblemError as FuseProblemError
from fused_engine.jobs.events import event_bus
from fused_engine.logging import LogContextMiddleware, get_context_vars
from fused_engine.schemas import HealthResponse, ProblemDetails, ProjectSummary

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

logger = logging.getLogger(__name__)
_LIGHT_SHELL_PATHS = {"/health", "/api/v1/health", "/api/v1/system/info", "/api/v1/system/shutdown"}
_BASE_ORIGINS = ["tauri://localhost", "http://tauri.localhost", "https://tauri.localhost", "http://localhost:1420", "http://127.0.0.1:1420", "http://localhost:5173", "http://127.0.0.1:5173"]
_EXCEPTION_MAP: dict[str, tuple[int, str, str, str]] = {
    "ReadOnlySQLViolationError": (403, "Read-Only SQL Violation", "SQL_READ_ONLY_VIOLATION", "Only read-only SELECT expressions and approved macros are permitted."),
    "ProjectLockError": (409, "Project Locked", "PROJECT_LOCKED", "Close any other FUSE window or process using this project directory."),
    "UnsupportedFormatError": (400, "Unsupported File Format", "UNSUPPORTED_FORMAT", "Provide .csv, .tsv, .parquet, .jsonl, .ndjson, or .xlsx."),
    "LegacyExcelFormatError": (422, "Legacy Excel Format", "LEGACY_EXCEL_FORMAT", "Convert legacy binary .xls files to .xlsx or CSV."),
    "EmptyFileError": (422, "Empty File", "EMPTY_FILE", "Provide a non-empty data file containing at least one header or row."),
    "SheetNotFoundError": (422, "Sheet Not Found", "SHEET_NOT_FOUND", "Verify that the requested sheet name exists in the workbook."),
    "CorruptedFileError": (422, "Corrupted File", "CORRUPTED_FILE", "Verify the file is not corrupted, truncated, or password-protected."),
    "ValidationError": (422, "Validation Error", "FUSE_VALIDATION_ERROR", "Fix the invalid fields in the request payload or configuration."),
    "IntegrityError": (409, "Database Constraint Conflict", "INTEGRITY_CONFLICT", "Verify referenced identifiers exist and unique constraints hold."),
}
_ROUTERS = ("projects", "ingest", "profile", "normalize", "libraries", "blocking", "comparisons", "training", "predict", "review", "dashboard", "outputs", "charts")


def _warmup_heavy_imports() -> None:
    for mod in ("duckdb", "pyarrow", "sqlglot", "splink", "igraph", *(f"fused_engine.api.routers.{n}" for n in _ROUTERS)):
        importlib.import_module(mod)
    from fused_engine.splink_layer._compat import verify_splink_compat

    verify_splink_compat()


def _mount_all_routers(app: FastAPI) -> None:
    if getattr(app.state, "routers_mounted", False):
        return
    for name in _ROUTERS:
        app.include_router(importlib.import_module(f"fused_engine.api.routers.{name}").router, prefix="/api/v1")
    app.openapi_schema, app.state.routers_mounted = None, True


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Initializing FUSE Engine API v%s", __version__)
    event_bus.reset()
    invalidate_cache_sync()
    app.state.shutdown_event = asyncio.Event()
    warmup_task: asyncio.Task[None] | None = None
    if not getattr(app.state, "routers_mounted", False):
        app.state.warmup_complete, app.state.warmup_error = asyncio.Event(), None

        async def _run_warmup() -> None:
            try:
                await asyncio.sleep(0)
                await asyncio.to_thread(_warmup_heavy_imports)
                _mount_all_routers(app)
            except Exception as exc:
                app.state.warmup_error = exc
                logger.exception("Background warmup task exception: %s", exc)
            finally:
                app.state.warmup_complete.set()

        warmup_task = asyncio.create_task(_run_warmup())
    yield
    app.state.shutdown_event.set()
    event_bus.shutdown()
    if warmup_task is not None and not warmup_task.done():
        warmup_task.cancel()
        with suppress(asyncio.CancelledError):
            await warmup_task
    with suppress(Exception):
        invalidate_cache_sync()
    with suppress(Exception):
        from fused_engine.jobs.manager import job_manager

        job_manager.shutdown()
    with suppress(Exception):
        if (store := get_optional_store()) is not None:
            store.close()
    with suppress(Exception):
        set_active_store(None)


def _problem_response(request: Request, err: FuseProblemError) -> CustomORJSONResponse:
    ctx = get_context_vars()
    rid = ctx.get("request_id") or request.headers.get("x-request-id")
    jid = ctx.get("job_id")
    body = ProblemDetails(
        type=err.problem_type,
        title=err.title,
        status=err.status_code,
        detail=str(err.detail),
        instance=str(request.url.path),
        remediation=err.remediation,
        code=err.code,
        request_id=str(rid) if rid is not None else None,
        job_id=str(jid) if jid is not None else None,
        context=err.context,
    )
    return CustomORJSONResponse(body.model_dump(mode="json"), status_code=err.status_code, media_type="application/problem+json", headers=dict(err.headers) if err.headers else {})


def _http_problem_response(request: Request, exc: StarletteHTTPException) -> CustomORJSONResponse:
    if isinstance(exc, FuseProblemError):
        return _problem_response(request, exc)
    raw_detail: object = exc.detail
    detail = raw_detail if isinstance(raw_detail, str) else str(raw_detail)
    err = FuseProblemError(exc.status_code, detail, title=getattr(exc, "title", None), problem_type="about:blank", headers=dict(exc.headers) if exc.headers else None)
    return _problem_response(request, err)


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> CustomORJSONResponse:
        return _http_problem_response(request, exc)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> CustomORJSONResponse:
        err = FuseProblemError(422, str(exc.errors()), title="Unprocessable Entity", problem_type="about:blank", context={"errors": len(exc.errors())})
        return _problem_response(request, err)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> CustomORJSONResponse:
        mp = next((_EXCEPTION_MAP[c.__name__] for c in type(exc).__mro__ if c.__name__ in _EXCEPTION_MAP), None)
        if mp is None and any(c.__name__ == "IngestReaderError" for c in type(exc).__mro__):
            mp = (400, "Ingestion Reader Error", "INGEST_READER_ERROR", "Verify file format, permissions, and encoding.")
        if mp is not None:
            return _problem_response(request, FuseProblemError(mp[0], str(exc), title=mp[1], code=mp[2], remediation=mp[3], problem_type="about:blank"))
        logger.exception("Unhandled server exception at %s: %s", request.url.path, exc)
        return _problem_response(request, FuseProblemError(500, "An unexpected internal server error occurred.", problem_type="about:blank"))


def create_app(title: str = "FUSE Engine API", version: str = __version__, docs_url: str | None = "/docs", openapi_url: str | None = "/openapi.json", *, defer_warmup: bool = False) -> FastAPI:  # noqa: C901  # ponytail: split when next touched
    # NOTE: Do NOT attach X-Frame-Options or override CSP on /api/v1/review/tool/* (S-03).
    app = FastAPI(
        title=title, version=version, description="FUSE record linkage, deduplication, and entity resolution engine REST API", docs_url=docs_url, openapi_url=openapi_url, default_response_class=CustomORJSONResponse, lifespan=lifespan
    )
    app.state.warmup_complete, app.state.warmup_error = asyncio.Event(), None
    if not defer_warmup:
        event_bus.reset()
        app.state.warmup_complete.set()
    app.state.shutdown_event, app.state.routers_mounted = asyncio.Event(), False

    @app.middleware("http")
    async def warmup_gate_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        req_path = request.url.path.rstrip("/") or "/"
        is_proj = req_path == "/api/v1/projects" and request.method == "GET"
        if is_proj and not getattr(request.app.state, "routers_mounted", False):
            try:
                verify_token(authorization=request.headers.get("authorization"))
            except StarletteHTTPException as exc:
                return _http_problem_response(request, exc)
            st = request.app.dependency_overrides.get(get_optional_store, get_optional_store)()
            items = [ProjectSummary(id=str(st.project_dir), name=str(st.read_config().get("name") or "Active Project"), path=str(st.project_dir)).model_dump()] if st else []
            return CustomORJSONResponse(items)
        if req_path not in _LIGHT_SHELL_PATHS and not is_proj:
            if (ev := getattr(request.app.state, "warmup_complete", None)) is not None and not ev.is_set():
                await ev.wait()
            if (werr := getattr(request.app.state, "warmup_error", None)) is not None:
                rem = "Inspect logs/fused_engine.log, verify bundled DuckDB extensions, and restart."
                return _problem_response(request, FuseProblemError(500, str(werr), title="Engine Warmup Failed", code="WARMUP_FAILED", remediation=rem, problem_type="https://fuse.local/problems/warmup-failed"))
        return await call_next(request)

    app.add_middleware(LogContextMiddleware)
    ep = os.environ.get("FUSED_FRONTEND_PORT", "").strip()
    extra = [f"http://localhost:{ep}", f"http://127.0.0.1:{ep}"] if ep.isascii() and ep.isdigit() and 1 <= int(ep) <= 65535 else []
    app.add_middleware(CORSMiddleware, allow_origins=[*_BASE_ORIGINS, *extra], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
    _register_exception_handlers(app)

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def root_health_check() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    app.include_router(system.router, prefix="/api/v1")
    if not defer_warmup:
        _mount_all_routers(app)
    return app
