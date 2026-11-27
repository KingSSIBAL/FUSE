"""Profile router: background profiling trigger, dataset profile, and column drilldown."""

from __future__ import annotations

import contextlib
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy import select

from fused_engine.api.deps import get_current_store, prob, require_col, require_ident, verify_token
from fused_engine.cache import cache, invalidate_cache_sync
from fused_engine.profile import ColumnProfile, get_profile_cache, get_recommended_normalizations, submit_profile_job
from fused_engine.schemas import JobSubmitResponse, ProfileColumnStats, ProfileResponse, ProfileTriggerRequest, SemanticTypesUpdateRequest, SemanticTypesUpdateResponse
from fused_engine.sqlutil import is_valid_parquet, table_exists
from fused_engine.storage.models import Job
from fused_engine.storage.store import ProjectStore

router = APIRouter(prefix="/profile", tags=["Profile"], dependencies=[Depends(verify_token)])


def _col_profile_to_schema(p: ColumnProfile, semantic_override: str | None = None) -> ProfileColumnStats:
    patterns = p.junk_stats.detected_patterns if p.junk_stats else []
    effective_sem = semantic_override or p.suggested_semantic_type
    return ProfileColumnStats(
        column=p.column_name,
        dtype=p.dtype,
        total_count=p.total_count,
        null_count=p.null_count,
        null_percentage=p.null_percentage,
        distinct_count=p.distinct_count,
        min_value=p.min_value,
        max_value=p.max_value,
        avg_string_length=p.avg_string_length,
        top_frequencies=p.top_frequencies or [],
        histogram_buckets=p.histogram_buckets or [],
        junk_stats=p.junk_stats,
        suggested_semantic_type=effective_sem,
        confidence=p.confidence,
        profiled_at=p.profiled_at,
        patterns=patterns,
        recommended_normalizations=get_recommended_normalizations(effective_sem or "unknown"),
    )


def _resolve_default_source(store: ProjectStore) -> str | None:
    sources = store.read_config().get("sources", [])
    if sources and isinstance(sources[0], dict) and isinstance(sources[0].get("name"), str) and sources[0]["name"]:
        return str(sources[0]["name"])
    if store.in_memory:
        return None
    for d, pat, pfx in ((store.project_dir / "cache", "profile_*.parquet", "profile_"), (store.project_dir / "sources", "*.parquet", "")):
        if d.exists():
            for f in sorted(d.glob(pat)):
                if is_valid_parquet(f):
                    return f.stem.removeprefix(pfx)
    return None


@router.post("", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def trigger_profile(source_name: Annotated[str | None, Query()] = None, req: ProfileTriggerRequest | None = None, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    if not (target := (req.source_name if req else None) or source_name):
        raise prob(status.HTTP_400_BAD_REQUEST, "MISSING_PARAMETER", "Missing required 'source_name' parameter in query or request body.", "Provide 'source_name' either as a query parameter or in the request body.")
    require_ident(target, "source name")
    for col in (req.columns or []) if req else []:
        require_col(col, "column")
    configured = {s.get("name") for s in (store.read_config().get("sources") or []) if isinstance(s, dict)}
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        has_view = table_exists(cur, f"src_{target}") or table_exists(cur, target)
        if target == "default" and target not in configured and not has_view and (fb := _resolve_default_source(store)) and fb != "default":
            require_ident(fb, "source name")
            target, has_view = fb, table_exists(cur, f"src_{fb}") or table_exists(cur, fb)
    if target not in configured and not has_view:
        raise prob(status.HTTP_404_NOT_FOUND, "SOURCE_NOT_FOUND", f"Source '{target}' not found. Please ingest source before profiling.", f"Ingest the dataset '{target}' via POST /api/v1/sources before running profiling.")
    with contextlib.suppress(Exception):
        invalidate_cache_sync("profile")
    job_id = submit_profile_job(store, target, columns=req.columns if req else None, sample_size=req.sample_size if req else None)
    return JobSubmitResponse(job_id=job_id, message=f"Profiling job for '{target}' queued")


@router.put("/semantic-types", response_model=SemanticTypesUpdateResponse)
def update_semantic_types(req: SemanticTypesUpdateRequest, store: ProjectStore = Depends(get_current_store)) -> SemanticTypesUpdateResponse:
    src = (req.source_name or "").strip()
    if src and src != "default":
        require_ident(src, "source name")
    for col in req.semantic_types:
        require_col(col, "column")
    cfg = store.read_config()
    sem = dict(raw) if isinstance(raw := cfg.get("semantic_types"), dict) else {}
    sources_cfg = cfg.get("sources", [])
    is_single = not isinstance(sources_cfg, list) or len(sources_cfg) <= 1
    if src and src != "default":
        for col, stype in req.semantic_types.items():
            sem[f"{src}.{col}"] = stype
            if is_single:
                sem[col] = stype
    else:
        sem.update(req.semantic_types)
        if isinstance(sources_cfg, list) and len(sources_cfg) == 1 and isinstance(sources_cfg[0], dict) and (s0_name := str(sources_cfg[0].get("name") or "").strip()):
            for col, stype in req.semantic_types.items():
                sem[f"{s0_name}.{col}"] = stype
    cfg["semantic_types"] = sem
    store.write_config(cfg)
    store.invalidate_downstream_stages("ingest", reason="Semantic types updated")
    with contextlib.suppress(Exception):
        invalidate_cache_sync("profile")
    return SemanticTypesUpdateResponse(status="updated", semantic_types=sem)


@cache(expire=300, namespace="profile")
def _load_profile(source_name: str, store: ProjectStore) -> ProfileResponse:
    require_ident(source_name, "source")
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        profile_data = get_profile_cache(cur, source_name)
        if profile_data is None and source_name == "default" and (fb := _resolve_default_source(store)) and fb != "default":
            source_name, profile_data = fb, get_profile_cache(cur, fb)
    if profile_data is None:
        with store.get_sqlite_session() as session:
            for j in session.execute(select(Job).where(Job.kind == "profile").order_by(Job.created_at.desc())).scalars():
                if j.params_json and j.params_json.get("source_name") == source_name and j.status in ("queued", "running"):
                    raise prob(
                        status.HTTP_404_NOT_FOUND,
                        "PROFILE_IN_PROGRESS",
                        f"Profiling for '{source_name}' is currently in progress (status: {j.status}, progress: {int((j.progress or 0.0) * 100)}%).",
                        "Wait for the background profiling job to finish before retrieving the profile.",
                    )
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "PROFILE_NOT_FOUND",
            f"Profile for source '{source_name}' has not been generated yet. Please submit a profiling job via POST /profile.",
            f"Submit a profiling job for '{source_name}' via POST /api/v1/profile first.",
        )
    raw_sem = store.read_config().get("semantic_types", {})
    sem = raw_sem if isinstance(raw_sem, dict) else {}
    cols = [_col_profile_to_schema(c, sem.get(f"{source_name}.{c.column_name}") or sem.get(c.column_name)) for c in profile_data.columns]
    return ProfileResponse(source=source_name, columns=cols, row_count=profile_data.row_count, profiled_at=profile_data.profiled_at.isoformat())


@router.get("", response_model=ProfileResponse)
def get_profile(response: Response, source_name: Annotated[str | None, Query()] = None, store: ProjectStore = Depends(get_current_store)) -> ProfileResponse:
    return _load_profile(source_name=source_name or "default", store=store, __fused_cache_response=response)  # type: ignore[call-arg]
