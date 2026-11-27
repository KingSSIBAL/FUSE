"""Ingest router: dataset ingestion, preview, column mapping, unique-id, and truth-column config."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm.attributes import flag_modified

from fused_engine.api.deps import get_current_store, prob, require_col, require_ident, verify_token
from fused_engine.api.responses import CustomORJSONResponse
from fused_engine.cache import invalidate_cache_sync
from fused_engine.errors import FuseProblemError
from fused_engine.ingest import IngestReaderError, _validate_source_file, get_effective_sources_dir, get_source_preview, run_ingest_job
from fused_engine.jobs.manager import job_manager
from fused_engine.logging import _format_utc_z
from fused_engine.profile import invalidate_profile_cache
from fused_engine.schemas import JobSubmitResponse, SourceIngestRequest, SourceMappingRequest, SourcePreviewRequest, SourcePreviewResponse, SourceTruthColumnRequest, SourceUniqueIdRequest
from fused_engine.schemas.ingest_projects import SourceMappingUpdateResponse, SourceTruthColumnUpdateResponse, SourceUniqueIdUpdateResponse
from fused_engine.sqlutil import describe_cols, drop_rel, escape_identifier, format_mapped_select_cols, invalidate_tf_cache, resolve_source_column_mapping, sql_str
from fused_engine.storage.models import Meta, _utc_now
from fused_engine.storage.store import ProjectStore, StalenessGraph

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

router = APIRouter(tags=["Sources"], dependencies=[Depends(verify_token)])


def _find_source_or_404(sources: list[Any], name: str) -> dict[str, Any]:
    dicts = [s for s in sources if isinstance(s, dict)]
    for s in dicts:
        if s.get("name") == name:
            return s
    if name == "default" and len(dicts) == 1:
        return dicts[0]
    raise prob(status.HTTP_404_NOT_FOUND, "SOURCE_NOT_FOUND", f"Source '{name}' not found", "Verify that the source has been ingested into the active project.")


@router.post("/sources", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def ingest_source(req: SourceIngestRequest, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    require_ident(req.name, "source name")
    require_col(req.unique_id_col, "unique ID column")
    if req.truth_col:
        require_col(req.truth_col, "truth column")
    _validate_source_file(req.file_path)
    return JobSubmitResponse(job_id=job_manager.submit_job(store=store, kind="import", params=req.model_dump(), runner=run_ingest_job), message=f"Ingestion job for '{req.name}' queued")


@router.get("/sources/{source_name}/preview", response_model=SourcePreviewResponse, response_class=CustomORJSONResponse)
def preview_source(source_name: str, limit: Annotated[int, Query(ge=1, le=1000)] = 50, offset: Annotated[int, Query(ge=0, le=2_147_483_647)] = 0, store: ProjectStore = Depends(get_current_store)) -> SourcePreviewResponse:
    require_ident(source_name, "source name")
    if source_name == "default":
        dicts = [s for s in (store.read_config().get("sources") or []) if isinstance(s, dict) and s.get("name")]
        if len(dicts) == 1:
            source_name = require_ident(str(dicts[0]["name"]), "source name")
    try:
        return get_source_preview(store=store, source_name=source_name, limit=limit, offset=offset)
    except (HTTPException, FuseProblemError, IngestReaderError):
        raise
    except Exception as exc:
        raise prob(status.HTTP_500_INTERNAL_SERVER_ERROR, "PREVIEW_FAILED", f"Failed to generate preview: {exc}", "Verify that the source file or table view is valid and accessible.") from exc


@router.post("/sources/preview", response_model=SourcePreviewResponse, response_class=CustomORJSONResponse)
def preview_source_post(req: SourcePreviewRequest, store: ProjectStore = Depends(get_current_store)) -> SourcePreviewResponse:
    if not req.file_path or not req.file_path.strip():
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "MISSING_FILE_PATH",
            "file_path is required for POST /api/v1/sources/preview.",
            "Provide a local file_path to preview, or use GET /api/v1/sources/{source_name}/preview for ingested sources.",
        )
    try:
        return get_source_preview(store=store, limit=req.limit, file_path=req.file_path)
    except (HTTPException, FuseProblemError, IngestReaderError):
        raise
    except Exception as exc:
        raise prob(status.HTTP_400_BAD_REQUEST, "PREVIEW_FAILED", f"Failed to preview source file: {exc}", "Verify file readability and format integrity.") from exc


def refresh_mapped_source_views(store: ProjectStore, sources: list[Any]) -> None:
    eff_dir = get_effective_sources_dir(store)
    cfg_s = [s for s in sources if isinstance(s, dict)]
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        for s in cfg_s:
            if not (s_name := str(s.get("name") or "")) or not (pq_file := eff_dir / f"{s_name}.parquet").is_file():
                continue
            if not (other_cols := [c for c in cur.read_parquet(str(pq_file)).columns if c != "__row"]):
                continue
            mapped = resolve_source_column_mapping(cfg_s, s_name, other_cols)
            view_name, q_view = f"src_{s_name}", escape_identifier(f"src_{s_name}")
            old_cols: list[str] = []
            with contextlib.suppress(Exception):
                old_cols = describe_cols(cur, view_name)
            if not mapped and old_cols == ["__row", *other_cols]:
                continue
            cols_sql = ", ".join(format_mapped_select_cols(other_cols, mapped))
            drop_rel(cur, view_name)
            cur.execute(f"CREATE OR REPLACE VIEW {q_view} AS SELECT row_number() OVER () AS __row, {cols_sql} FROM read_parquet({sql_str(pq_file.resolve().as_posix())});")
            cur.execute(f"SELECT 1 FROM {q_view} LIMIT 0").fetchall()
            invalidate_profile_cache(cur, s_name, project_store=store)
            invalidate_profile_cache(cur, view_name, project_store=store)
            for ns in ("profile", "tables", "charts", "comparisons"):
                invalidate_cache_sync(ns)
            drop_rel(cur, f"norm_{s_name}")
            invalidate_tf_cache(cur, None if store.in_memory else store.cache_dir)
            if not store.in_memory:
                (store.cache_dir / f"norm_{s_name}.parquet").unlink(missing_ok=True)


def _sync_unique_id_column_name(cfg: dict[str, Any], sources: list[Any]) -> None:
    uids = {str(u).strip() for s in sources if isinstance(s, dict) and (u := s.get("unique_id_col")) and str(u).strip()}
    if len(uids) == 1:
        cfg["unique_id_column_name"] = next(iter(uids))
    elif len(uids) > 1:
        cfg.pop("unique_id_column_name", None)


def _remap_source_special_cols(store: ProjectStore, sources: list[Any], target_source: dict[str, Any], new_mapping: dict[str, str]) -> None:  # noqa: C901  # ponytail: split when next touched
    cfg_s = [s for s in sources if isinstance(s, dict)]
    eff_dir = get_effective_sources_dir(store)
    raw_cols: dict[str, list[str]] = {}
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        for s in cfg_s:
            if not (s_name := str(s.get("name") or "")):
                continue
            if (pq_file := eff_dir / f"{s_name}.parquet").is_file():
                raw_cols[s_name] = [c for c in cur.read_parquet(str(pq_file)).columns if c != "__row"]
            else:
                raw_cols[s_name] = [c for c in sorted(_resolve_source_columns(store, s_name, s)) if c != "__row"]
    t_name = str(target_source.get("name") or "")
    unmapped = {c.lower() for c in raw_cols.get(t_name, ()) if c not in new_mapping and c != "__row"}
    for k, v in new_mapping.items():
        if k.lower() != v.lower() and v.lower() in unmapped:
            raise prob(
                status.HTTP_400_BAD_REQUEST,
                "INVALID_COLUMN_MAPPING",
                f"Target canonical column '{v}' collides with an unmapped column on source '{t_name or 'default'}'.",
                "Map or rename the colliding source column, or choose a distinct canonical column name.",
            )
    old_mapped = {s_name: resolve_source_column_mapping(cfg_s, s_name, cols) for s_name, cols in raw_cols.items()}
    target_source["mapping"] = new_mapping
    for s in cfg_s:
        if not (s_name := str(s.get("name") or "")) or s_name not in raw_cols:
            continue
        inv_old = {v: k for k, v in old_mapped.get(s_name, {}).items()}
        new_mapped = resolve_source_column_mapping(cfg_s, s_name, raw_cols[s_name])
        if (uid := s.get("unique_id_col")) and str(uid) != "__row":
            raw_uid = inv_old.get(str(uid), str(uid))
            s["unique_id_col"] = new_mapped.get(raw_uid, raw_uid)
        if (tc := s.get("truth_col")) and str(tc) != "__none__":
            raw_tc = inv_old.get(str(tc), str(tc))
            s["truth_col"] = new_mapped.get(raw_tc, raw_tc)


@router.put("/sources/mapping", response_model=SourceMappingUpdateResponse)
def update_source_mapping(req: SourceMappingRequest, store: ProjectStore = Depends(get_current_store)) -> SourceMappingUpdateResponse:
    require_ident(req.source_name, "source name")
    seen_targets: set[str] = set()
    for k, v in req.mapping.items():
        require_col(k, "mapping column")
        require_ident(v, "canonical column")
        v_low = v.lower()
        if v_low == "__row":
            raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_COLUMN_MAPPING", "Cannot map a column to reserved internal column '__row'.", "Choose a different canonical column name.")
        if v_low in seen_targets:
            raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_COLUMN_MAPPING", f"Duplicate target canonical column '{v}' in mapping.", "Ensure each target canonical column name is unique.")
        seen_targets.add(v_low)
    cfg = store.read_config()
    sources = list(cfg.get("sources") or [])
    target_source = _find_source_or_404(sources, req.source_name)
    _remap_source_special_cols(store, sources, target_source, req.mapping)
    _sync_unique_id_column_name(cfg, sources)
    cfg["sources"] = sources
    refresh_mapped_source_views(store, sources)
    store.write_config(cfg)
    for ns in ("profile", "tables", "charts", "comparisons"):
        invalidate_cache_sync(ns)
    store.invalidate_downstream_stages("ingest", reason=f"Column mapping updated for '{req.source_name}'")
    return SourceMappingUpdateResponse(status="updated", source_name=req.source_name, mapping=req.mapping)


def _resolve_source_columns(store: ProjectStore, source_name: str, target_source: dict[str, Any], prefer_duckdb: bool = False) -> set[str]:
    cols: set[str] = set() if prefer_duckdb else set(target_source.get("columns") or [])
    if cols:
        return cols
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        for tbl in (f"src_{source_name}", source_name, f"norm_{source_name}") if prefer_duckdb else (f"src_{source_name}", source_name):
            with contextlib.suppress(Exception):
                cols.update(describe_cols(cur, tbl))
                if cols and not prefer_duckdb:
                    break
        if cols:
            return cols
        if (pq_file := get_effective_sources_dir(store) / f"{source_name}.parquet").is_file():
            with contextlib.suppress(Exception):
                return set(cur.read_parquet(str(pq_file)).columns)
    return set(target_source.get("columns") or [])


@router.put("/sources/unique-id", response_model=SourceUniqueIdUpdateResponse)
def update_source_unique_id(req: SourceUniqueIdRequest, store: ProjectStore = Depends(get_current_store)) -> SourceUniqueIdUpdateResponse:
    require_ident(req.source_name, "source name")
    require_col(req.unique_id_col, "unique ID column")
    cfg = store.read_config()
    sources = list(cfg.get("sources") or [])
    target_source = _find_source_or_404(sources, req.source_name)
    actual_name = str(target_source.get("name") or req.source_name)
    resolved_id = req.unique_id_col
    if req.unique_id_col != "__row":
        schema_cols = _resolve_source_columns(store, actual_name, target_source, prefer_duckdb=True)
        if schema_cols and req.unique_id_col not in schema_cols:
            if (matched := {c.lower(): c for c in sorted(schema_cols)}.get(req.unique_id_col.lower())) is None:
                raise prob(
                    status.HTTP_400_BAD_REQUEST, "COLUMN_NOT_FOUND", f"Column '{req.unique_id_col}' does not exist in schema for source '{req.source_name}'", f"Ensure '{req.unique_id_col}' exists in the source columns or table view."
                )
            resolved_id = matched
    prev_uid = target_source.get("unique_id_col")
    target_source["unique_id_col"] = resolved_id
    _sync_unique_id_column_name(cfg, sources)
    cfg["sources"] = sources
    store.write_config(cfg)
    for ns in ("charts", "comparisons"):
        invalidate_cache_sync(ns)
    if prev_uid != resolved_id:
        store.invalidate_downstream_stages("ingest", reason=f"Unique ID updated for '{req.source_name}'")
    return SourceUniqueIdUpdateResponse(status="updated", source_name=req.source_name, unique_id_col=resolved_id)


def _mark_evaluation_stages_stale(store: ProjectStore, reason: str) -> None:
    def _tx(session: Session) -> None:
        if (meta := session.get(Meta, 1)) is None:
            return
        state, now_iso = StalenessGraph.ensure_initialized(meta.stage_state_json), _format_utc_z()
        state["dashboard"] = {"status": "stale", "stale_reason": reason, "stale_since": now_iso}
        if state.get("review", {}).get("status") == "done":
            state["review"] = {"status": "stale", "stale_reason": reason, "stale_since": now_iso}
        meta.stage_state_json, meta.updated_at = state, _utc_now()
        flag_modified(meta, "stage_state_json")
        session.add(meta)

    store.run_in_transaction(_tx)
    for ns in ("charts", "dashboard"):
        invalidate_cache_sync(ns)


@router.put("/sources/truth-column", response_model=SourceTruthColumnUpdateResponse)
def update_source_truth_column(req: SourceTruthColumnRequest, store: ProjectStore = Depends(get_current_store)) -> SourceTruthColumnUpdateResponse:
    require_ident(req.source_name, "source name")
    if req.truth_col:
        require_col(req.truth_col, "truth column")
    cfg = store.read_config()
    sources = list(cfg.get("sources") or [])
    target_source = _find_source_or_404(sources, req.source_name)
    actual_name = str(target_source.get("name") or req.source_name)
    resolved = req.truth_col
    if req.truth_col and req.truth_col != "__none__":
        avail_cols = _resolve_source_columns(store, actual_name, target_source, prefer_duckdb=True)
        if avail_cols and req.truth_col not in avail_cols:
            if (matched := {c.lower(): c for c in sorted(avail_cols)}.get(req.truth_col.lower())) is None:
                raise prob(
                    status.HTTP_400_BAD_REQUEST, "COLUMN_NOT_FOUND", f"Column '{req.truth_col}' does not exist in schema for source '{req.source_name}'", f"Ensure '{req.truth_col}' exists in the source columns or mounted table view."
                )
            resolved = matched
    target_source["truth_col"] = resolved if (resolved and resolved != "__none__") else "__none__"
    cfg["sources"] = sources
    store.write_config(cfg)
    _mark_evaluation_stages_stale(store, f"Ground-truth column updated for '{req.source_name}'")
    return SourceTruthColumnUpdateResponse(status="updated", source_name=req.source_name, truth_col=None if (not resolved or resolved == "__none__") else resolved)
