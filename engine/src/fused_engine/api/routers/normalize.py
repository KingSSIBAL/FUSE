"""Normalize router: cleaning macro replace/list, live preview, and background normalization job."""

from __future__ import annotations

import contextlib

import duckdb
from fastapi import APIRouter, Depends, status

from fused_engine.api.deps import get_current_store, prob, read_config_models, require_col, require_ident, save_config_models, verify_token
from fused_engine.cache import invalidate_cache_sync
from fused_engine.jobs.manager import job_manager
from fused_engine.libraries import SynonymStore
from fused_engine.normalize import MacroCompiler, preview_macro_transformations, submit_normalize_job
from fused_engine.schemas import JobSubmitResponse, MacroDefinition, MacroPreviewRequest, MacroPreviewResponse, NormalizeTriggerRequest
from fused_engine.sqlutil import ReadOnlySQLViolationError, table_exists
from fused_engine.storage.store import ProjectStore

router = APIRouter(prefix="/normalize", tags=["Normalize"], dependencies=[Depends(verify_token)])


def _validate_macro(macro: MacroDefinition, synonym_store: SynonymStore) -> None:
    require_col(macro.input_column, "input column")
    require_col(macro.output_column, "output column")
    if macro.output_column.strip().lower() == "__row":
        raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_COLUMN_NAME", "Output column cannot be reserved '__row'", "Choose a non-reserved output column name.")
    try:
        MacroCompiler.compile(macro, synonym_store=synonym_store)
    except ReadOnlySQLViolationError as exc:
        raise prob(status.HTTP_403_FORBIDDEN, "SQL_READ_ONLY_VIOLATION", str(exc), "Only read-only SELECT expressions and approved macros are permitted.", title="Read-Only SQL Violation") from exc
    except (ValueError, TypeError, duckdb.Error) as exc:
        raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "INVALID_MACRO_DEFINITION", str(exc), "Verify macro step types, parameters, and SQL syntax.") from exc


@router.get("/macros", response_model=list[MacroDefinition])
def list_macros(store: ProjectStore = Depends(get_current_store)) -> list[MacroDefinition]:
    return read_config_models(store, "macros", MacroDefinition)


@router.put("/macros", response_model=list[MacroDefinition])
def put_macros(macros: list[MacroDefinition], store: ProjectStore = Depends(get_current_store)) -> list[MacroDefinition]:
    syn_store = SynonymStore(store)
    for macro in macros:
        _validate_macro(macro, syn_store)
    save_config_models(store, "macros", macros)
    with contextlib.suppress(Exception):
        store.invalidate_normalization_artifacts(reason="Cleaning macros replaced")
    for ns in ("tables", "charts"):
        invalidate_cache_sync(ns)
    return macros


@router.post("/macros/preview", response_model=MacroPreviewResponse)
def preview_macro(req: MacroPreviewRequest, store: ProjectStore = Depends(get_current_store)) -> MacroPreviewResponse:
    syn_store = SynonymStore(store)
    _validate_macro(req.macro, syn_store)
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        try:
            return preview_macro_transformations(macro=req.macro, sample_values=req.sample_values, con=con, synonym_store=syn_store)
        except ReadOnlySQLViolationError as exc:
            raise prob(status.HTTP_403_FORBIDDEN, "SQL_READ_ONLY_VIOLATION", str(exc), "Only read-only SELECT expressions and approved macros are permitted.", title="Read-Only SQL Violation") from exc
        except (ValueError, TypeError, duckdb.Error) as exc:
            raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, "INVALID_MACRO_DEFINITION", str(exc), "Verify macro step types, parameters, and SQL syntax before previewing.") from exc


@router.post("", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def trigger_normalize(body: NormalizeTriggerRequest | None = None, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:  # noqa: C901  # ponytail: split when next touched
    syn_store = SynonymStore(store)
    if body and body.macros is not None:
        for macro in body.macros:
            _validate_macro(macro, syn_store)
    req_source = body.source_name if body else None
    cfg_names = [str(s["name"]) for s in (store.read_config().get("sources") or []) if isinstance(s, dict) and s.get("name")]
    if req_source == "default" and len(cfg_names) == 1:
        req_source = cfg_names[0]
    configured = set(cfg_names)
    if req_source:
        targets = [req_source]
    else:
        targets = cfg_names
        if not targets:
            raise prob(status.HTTP_400_BAD_REQUEST, "MISSING_PARAMETER", "No source_name specified and none found in project configuration", "Provide 'source_name' in the request body or ingest a source dataset first.")

    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        for t in targets:
            require_ident(t, "source name")
            has_view = table_exists(cur, f"src_{t}") or table_exists(cur, t)
            if t not in configured and not has_view:
                raise prob(status.HTTP_404_NOT_FOUND, "SOURCE_NOT_FOUND", f"Source '{t}' not found. Please ingest source before normalizing.", "Ingest the source dataset via POST /api/v1/sources before triggering normalization.")

    if not body or body.macros is None:
        for macro in read_config_models(store, "macros", MacroDefinition):
            _validate_macro(macro, syn_store)

    return JobSubmitResponse(job_id=submit_normalize_job(job_manager=job_manager, store=store, source_name=req_source, macros=body.macros if body else None), message="Normalization pipeline queued")
