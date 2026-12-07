"""Outputs export, model-package, and incremental matching routes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from fused_engine.api.deps import get_current_store, prob, require_ident, verify_token, write_safe_text_export
from fused_engine.api.routers.outputs_export.delta_stage import DeltaSourceSession as DeltaSourceSession
from fused_engine.api.routers.outputs_export.delta_stage import open_delta_relation as open_delta_relation
from fused_engine.api.routers.outputs_export.incremental import _execute_incremental_job as _execute_incremental_job
from fused_engine.api.routers.outputs_export.incremental import _mark_stages_stale as _mark_stages_stale
from fused_engine.api.routers.outputs_export.incremental import _resolve_incremental_model as _resolve_incremental_model
from fused_engine.api.routers.outputs_export.incremental import (
    _resolve_model_and_clusters_table as _resolve_model_and_clusters_table,
)
from fused_engine.cluster.runner import match_incremental_subgraph as match_incremental_subgraph
from fused_engine.cluster.runner import persist_incremental_results as persist_incremental_results
from fused_engine.export import (
    collect_lineage_libraries,
    parse_survivorship_config,
    preview_golden_records,
    resolve_export_destination,
    run_export_job,
)
from fused_engine.export import execute_clusters_export_job as execute_clusters_export_job
from fused_engine.jobs.manager import job_manager
from fused_engine.profile import invalidate_profile_cache as invalidate_profile_cache
from fused_engine.schemas import (
    ExportRequest,
    IncrementalMatchRequest,
    JobSubmitResponse,
    ModelPackageResponse,
    SurvivorshipConfig,
    SurvivorshipConfigResponse,
)
from fused_engine.sqlutil import (
    ReadOnlySQLViolationError,
    build_uk_rap_provenance,
    resolve_link_type,
    validate_where_clause,
)
from fused_engine.storage.models import canonical_model_version_id, version_variants
from fused_engine.storage.store import ProjectStore

router = APIRouter(tags=["Outputs"], dependencies=[Depends(verify_token)])


@router.post("/outputs/export", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_export(req: ExportRequest, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    target_table = req.table_name or (
        "scored_pairs"
        if req.export_type == "pairs"
        else ("clusters" if req.export_type == "clusters" else req.export_type or "clusters")
    )
    require_ident(target_table, "table name")
    if req.where_clause:
        try:
            validate_where_clause(req.where_clause)
        except ReadOnlySQLViolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    fmt_key = "xlsx" if str(req.export_type or "").strip().lower() == "excel" else (req.format or "csv").strip().lower()
    allowed_suffixes = {
        "xlsx": (".xlsx",),
        "csv": (".csv",),
        "tsv": (".tsv", ".csv"),
        "parquet": (".parquet", ".pq"),
    }.get(fmt_key, ())
    try:
        resolve_export_destination(req.destination_path, store, allowed_suffixes=allowed_suffixes, mkdir=False)
    except (ValueError, OSError) as exc:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_EXPORT_DESTINATION",
            str(exc),
            "Provide a valid writable export destination path.",
        ) from exc
    use_weighted_clusters = req.table_name is None and req.export_type in (
        None,
        "clusters",
        "excel",
        "golden_records",
        "posterior_mi",
    )
    runner = execute_clusters_export_job if use_weighted_clusters else run_export_job
    return JobSubmitResponse(
        job_id=job_manager.submit_job(store=store, kind="export", params=req.model_dump(), runner=runner),
        message=f"Export job ({req.export_type}) queued",
    )


@router.post("/outputs/export/excel", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_excel_export(req: ExportRequest, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    req.format = "xlsx"
    return submit_export(req=req, store=store)


def _build_survivorship_response(
    store: ProjectStore, surv_cfg: SurvivorshipConfig, model_version: str | None, preview_limit: int
) -> SurvivorshipConfigResponse:
    con = store.get_duckdb_cursor()
    try:
        preview_data = preview_golden_records(con, store, surv_cfg, model_version=model_version, limit=preview_limit)
    finally:
        con.close()
    return SurvivorshipConfigResponse.model_validate({"config": surv_cfg, **preview_data})


@router.get("/outputs/survivorship", response_model=SurvivorshipConfigResponse)
def get_survivorship_config(
    model_version: str | None = Query(None),
    preview_limit: int = Query(default=10, ge=1, le=50),
    store: ProjectStore = Depends(get_current_store),
) -> SurvivorshipConfigResponse:
    return _build_survivorship_response(
        store, parse_survivorship_config(store.read_config()), model_version, preview_limit
    )


@router.put("/outputs/survivorship", response_model=SurvivorshipConfigResponse)
def update_survivorship_config(
    req: SurvivorshipConfig,
    model_version: str | None = Query(None),
    preview_limit: int = Query(default=10, ge=1, le=50),
    store: ProjectStore = Depends(get_current_store),
) -> SurvivorshipConfigResponse:
    surv_payload = req.model_dump(mode="json")

    def _set_survivorship(cfg: dict[str, Any]) -> None:
        cfg["survivorship"] = surv_payload

    store.update_config(_set_survivorship)
    return _build_survivorship_response(store, req, model_version, preview_limit)


@router.get("/outputs/model-package", response_model=ModelPackageResponse)
def get_model_package(
    model_version: str | None = Query(None),
    destination_path: Annotated[str | None, Query()] = None,
    store: ProjectStore = Depends(get_current_store),
) -> ModelPackageResponse:
    cfg = store.read_config()
    req_mv = model_version.strip() if isinstance(model_version, str) and model_version.strip() else None
    mv = store.get_active_or_latest_model(req_mv)
    if req_mv is not None and mv is None:
        default_ver = canonical_model_version_id(str(cfg.get("active_model_version") or "v0001"))
        if store.get_active_or_latest_model() is not None or canonical_model_version_id(req_mv) not in set(
            version_variants(default_ver)
        ):
            raise prob(
                status.HTTP_404_NOT_FOUND,
                "MODEL_NOT_FOUND",
                f"Model version '{req_mv}' not found.",
                "Specify an existing model version or omit model_version.",
            )
    prov = build_uk_rap_provenance(cfg, seed=mv.seed if mv is not None else None)
    target_version = (mv.version if mv else None) or req_mv or str(cfg.get("active_model_version", "v0001"))
    splink_settings = (
        {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}
        if (mv and mv.settings_json)
        else {
            "link_type": resolve_link_type(cfg, len(cfg.get("sources") or ())),
            "comparisons": cfg.get("comparisons") or [],
            "blocking_rules_to_generate_predictions": cfg.get("blocking") or [],
        }
    )
    pkg = ModelPackageResponse(
        model_version=target_version,
        splink_settings=splink_settings,
        macros_config=cfg.get("macros") or [],
        libraries_snapshot=collect_lineage_libraries(store, cfg),
        exported_at=datetime.now(UTC).isoformat(),
        seed=int(prov["seed"]),
        settings_hash16=str(prov["settings_hash16"]),
        splink_version=str(prov["splink_version"]),
        duckdb_version=str(prov["duckdb_version"]),
    )
    if destination_path is not None:
        write_safe_text_export(
            destination_path,
            (".json",),
            json.dumps(pkg.model_dump(mode="json"), indent=2),
            store,
            error_code="INVALID_PACKAGE_DESTINATION",
        )
    return pkg


@router.post("/outputs/incremental", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_incremental_match(
    req: IncrementalMatchRequest, store: ProjectStore = Depends(get_current_store)
) -> JobSubmitResponse:
    req.source_name = require_ident(req.source_name.strip(), "source_name")
    con = store.get_duckdb_cursor()
    try:
        _resolve_incremental_model(con, store, store.read_config(), (req.model_version or "").strip())
    finally:
        con.close()
    job_id = job_manager.submit_job(
        store=store,
        kind="incremental_match",
        params=req.model_dump(),
        runner=lambda ctx: _execute_incremental_job(ctx, store, req),
    )
    return JobSubmitResponse(job_id=job_id, message=f"Incremental match job for '{req.source_name}' queued")
