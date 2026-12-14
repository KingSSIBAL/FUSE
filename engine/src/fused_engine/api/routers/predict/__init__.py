"""Predict router: preflight estimation, prediction scoring, clustering, and pairs preview."""

from __future__ import annotations

import contextlib
import math
import re
import shutil as shutil
from typing import TYPE_CHECKING, Annotated, Any

import duckdb
import pyarrow.parquet as pq
from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import func, select

from fused_engine.api.deps import get_current_store, lookup_model_version, prob, verify_token
from fused_engine.api.responses import CustomORJSONResponse
from fused_engine.api.routers.dashboard import (
    ClusterModelSnapshot,
    resolve_cached_cluster_metrics,
    snapshot_model_for_cluster_cache,
)
from fused_engine.api.routers.predict.pair_scoring import compute_preview_calibrated_probs, score_single_pair_preview
from fused_engine.api.routers.predict.preflight import _ACTIVE_PREFLIGHT_CURSORS as _ACTIVE_PREFLIGHT_CURSORS
from fused_engine.api.routers.predict.preflight import _PREFLIGHT_EXACT_EDGE_LIMIT as _PREFLIGHT_EXACT_EDGE_LIMIT
from fused_engine.api.routers.predict.preflight import (
    _check_finite,
    _disk_free_bytes,
    _evaluate_preflight,
    _release_preflight_cursor,
    _swap_preflight_cursor,
)
from fused_engine.api.routers.predict.preflight import _estimate_scored_threshold as _estimate_scored_threshold
from fused_engine.cluster.runner import resolve_ltt_threshold_preset, run_cluster_job
from fused_engine.jobs.manager import job_manager
from fused_engine.predict import estimate_predict_resources as estimate_predict_resources
from fused_engine.predict import run_predict_job
from fused_engine.schemas import (
    ClusterRequest,
    JobSubmitResponse,
    PairsPreviewResponse,
    PredictRequest,
    PredictStatusResponse,
    PreflightRequest,
    PreflightResponse,
    ScoredPairPreviewItem,
    ScorePairRequest,
)
from fused_engine.sqlutil import (
    describe_cols,
    escape_identifier,
    is_valid_parquet,
    preferred_uid_from_cfg,
    resolve_active_clusters_table,
    resolve_pair_id_col,
    table_exists,
)
from fused_engine.storage.models import Job, JobCheckpoint, canonical_model_version_id, version_variants
from fused_engine.storage.store import ProjectStore, find_scored_parquets, find_scored_source_for_con

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from fused_engine.api.deps import DuckCon

router = APIRouter(tags=["Predict"], dependencies=[Depends(verify_token)])


@router.post("/predict/preflight", response_model=PreflightResponse)
def predict_preflight(req: PreflightRequest, store: ProjectStore = Depends(get_current_store)) -> PreflightResponse:
    _check_finite(req.threshold_match_weight, "INVALID_THRESHOLD_WEIGHT", "threshold_match_weight")
    disk_free, store_key = _disk_free_bytes(store), id(store)
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        _swap_preflight_cursor(store_key, con)
        try:
            return _evaluate_preflight(con, store, req, disk_free)
        except duckdb.InterruptException:
            raise prob(
                status.HTTP_409_CONFLICT,
                "PREFLIGHT_SUPERSEDED",
                "Preflight query was superseded by a newer request.",
                "Wait for the latest preflight estimate to complete.",
            ) from None
        finally:
            _release_preflight_cursor(store_key, con)


def _normalize_threshold_params(req: PredictRequest | ClusterRequest) -> dict[str, Any]:
    params = req.model_dump()
    if req.threshold is not None:
        if req.threshold_match_weight is None:
            p = min(1.0 - 1e-6, max(1e-6, float(req.threshold)))
            params["threshold_match_weight"] = math.log2(p / (1.0 - p))
        params["threshold"] = None
    return params


@router.post("/predict", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_predict(req: PredictRequest, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    if not req.model_version or not req.model_version.strip():
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_MODEL_VERSION",
            "Model version must be a non-empty string.",
            "Specify a valid trained model version to score against.",
        )
    _check_finite(req.threshold, "INVALID_THRESHOLD", "threshold", prob_bounds=True)
    _check_finite(req.threshold_match_weight, "INVALID_THRESHOLD_WEIGHT", "threshold_match_weight")
    if req.chunk_size is not None and not (1 <= req.chunk_size <= 10_000_000):
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_CHUNK_SIZE",
            f"Invalid chunk_size '{req.chunk_size}': must be between 1 and 10,000,000.",
            "Specify a chunk size between 1 and 10,000,000.",
        )
    if req.num_chunks is not None and not (1 <= req.num_chunks <= 10_000):
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_NUM_CHUNKS",
            f"Invalid num_chunks '{req.num_chunks}': must be between 1 and 10,000.",
            "Specify num_chunks between 1 and 10,000.",
        )
    if req.sample_fraction is not None and (
        math.isnan(req.sample_fraction) or math.isinf(req.sample_fraction) or not (0.0 < req.sample_fraction <= 1.0)
    ):
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_SAMPLE_FRACTION",
            f"Invalid sample_fraction '{req.sample_fraction}': must be in (0.0, 1.0].",
            "Provide a sample_fraction strictly greater than 0.0 and <= 1.0.",
        )
    if req.pool_size is not None and req.pool_size < 1:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_POOL_SIZE",
            f"Invalid pool_size '{req.pool_size}': must be >= 1.",
            "Provide a pool_size >= 1.",
        )
    return JobSubmitResponse(
        job_id=job_manager.submit_job(
            store=store, kind=f"score_{req.mode}", params=_normalize_threshold_params(req), runner=run_predict_job
        ),
        message=f"Prediction scoring ({req.mode}) queued",
    )


@router.post("/predict/cluster", response_model=JobSubmitResponse, status_code=status.HTTP_202_ACCEPTED)
def submit_clustering(req: ClusterRequest, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    _check_finite(req.threshold, "INVALID_THRESHOLD", "threshold", prob_bounds=True)
    _check_finite(req.threshold_match_weight, "INVALID_THRESHOLD_WEIGHT", "threshold_match_weight")
    if req.hairball_node_cutoff is not None and req.hairball_node_cutoff < 1:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_HAIRBALL_CUTOFF",
            f"Invalid hairball_node_cutoff '{req.hairball_node_cutoff}': must be >= 1.",
            "Provide a hairball cutoff >= 1.",
        )
    params = _normalize_threshold_params(req)
    if (preset_mw := resolve_ltt_threshold_preset(store.read_config(), req.threshold_preset)) is not None:
        params["threshold_match_weight"] = preset_mw
        params["threshold"] = None
        params["auto_threshold"] = False
    return JobSubmitResponse(
        job_id=job_manager.submit_job(store=store, kind="cluster", params=params, runner=run_cluster_job),
        message="Clustering and graph metrics queued",
    )


def _clusters_model_version(con: DuckCon, clusters_tbl: str) -> str | None:
    source = clusters_tbl
    if not re.fullmatch(r"clusters_v\d+", clusters_tbl):
        row = con.execute(
            "SELECT sql FROM duckdb_views() WHERE view_name = ? AND schema_name = 'main'", [clusters_tbl]
        ).fetchone()
        source = str(row[0]) if row and row[0] else ""
    return m.group(1) if (m := re.search(r"clusters_(v\d+)", source)) else None


def _scan_scored_parquet_rows(
    store: ProjectStore, active_ver: str | None, target: list[Path]
) -> tuple[int, str | None]:
    count, detected_ver = 0, active_ver
    for sf in target:
        with contextlib.suppress(Exception):
            count += pq.read_metadata(sf).num_rows
            if detected_ver is None:
                detected_ver = next(
                    (p for p in sf.relative_to(store.project_dir).parts if re.fullmatch(r"v\d+", p)), None
                )
    if count > 0:
        store.update_table_count("scored_pairs", count)
    return count, detected_ver


def _is_pool_ready(store: ProjectStore, active_ver: str | None) -> bool:
    if store.in_memory:
        with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
            return table_exists(con, "review_pool")
        return False
    if not store.project_dir.exists():
        return False
    ah = str((store.read_config() or {}).get("active_blocking_hash") or "").strip()
    if ah:
        pairs_ah = store.project_dir / "pairs" / ah
        raw_pools = pairs_ah.glob("pool/*.parquet") if pairs_ah.is_dir() else iter(())
    else:
        raw_pools = store.project_dir.glob("pairs/**/pool/*.parquet")
    pool_files = [f for f in raw_pools if f.is_file() and is_valid_parquet(f)]
    if not pool_files or active_ver is None:
        return bool(pool_files)
    ver_forms = set(version_variants(active_ver))
    tags = ver_forms | {f"review_pool_{v}" for v in ver_forms}
    has_ver_pool = any(
        re.match(r"^(?:review_pool_)?v\d+$", pf.stem)
        or any(re.match(r"^v\d+$", pt) for pt in pf.relative_to(store.project_dir).parts)
        for pf in pool_files
    )
    return (
        any(any(t in pf.relative_to(store.project_dir).parts or pf.stem == t for t in tags) for pf in pool_files)
        if has_ver_pool
        else True
    )


def _resolve_checkpoint_scored_count(store: ProjectStore, active_ver: str | None) -> tuple[int, str | None]:
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        latest_job = session.scalar(
            select(Job)
            .where(Job.kind.in_(["score_full", "score_pool", "predict"]), Job.status == "done")
            .order_by(Job.created_at.desc())
            .limit(1)
        )
        job_ver = (latest_job.params_json or {}).get("model_version") if latest_job else None
        if latest_job and (
            active_ver is None
            or (job_ver and canonical_model_version_id(str(job_ver)) == canonical_model_version_id(active_ver))
        ):
            base_q = select(func.sum(JobCheckpoint.row_count)).where(
                JobCheckpoint.job_id == latest_job.id, JobCheckpoint.status == "done"
            )
            row_sum = session.scalar(base_q.where(JobCheckpoint.step == "score_chunk"))
            if row_sum is None:
                row_sum = session.scalar(base_q.where(JobCheckpoint.step == "score"))
            return (int(row_sum) if row_sum else 0), (str(job_ver) if job_ver else active_ver)
    return 0, active_ver


def _resolve_scored_status(store: ProjectStore, active_ver: str | None) -> tuple[int, str | None]:
    if target := find_scored_parquets(store, active_ver, fallback_any=active_ver is None):
        return _scan_scored_parquet_rows(store, active_ver, target)
    count = store.get_table_counts().get("scored_pairs", 0) if active_ver is None else 0
    if count == 0:
        with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
            if (src := find_scored_source_for_con(con, store, active_ver, fallback_any=active_ver is None)) is not None:
                row = con.execute(f"SELECT COUNT(*) FROM {src}").fetchone()  # noqa: S608
                count = int(row[0]) if row and row[0] else 0
    if count > 0:
        return count, active_ver
    return _resolve_checkpoint_scored_count(store, active_ver)


def _match_clusters_model_snapshot(
    store: ProjectStore, clusters_mv: str | None, active_snap: ClusterModelSnapshot | None
) -> ClusterModelSnapshot | None:
    if not clusters_mv:
        return active_snap
    if active_snap is not None and canonical_model_version_id(active_snap.version) == canonical_model_version_id(
        clusters_mv
    ):
        return active_snap
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        return snapshot_model_for_cluster_cache(lookup_model_version(session, clusters_mv))
    return None


def _resolve_clusters_status(store: ProjectStore, active_snap: ClusterModelSnapshot | None) -> tuple[int, str | None]:
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
        if clusters_tbl := resolve_active_clusters_table(con):
            clusters_mv = _clusters_model_version(con, clusters_tbl)
            if (mv_snap := _match_clusters_model_snapshot(store, clusters_mv, active_snap)) is not None:
                cm = resolve_cached_cluster_metrics(store, con, clusters_tbl, mv_snap)
                return int(cm.get("total_clusters", 0)), clusters_mv
            c_row = con.execute(f"SELECT COUNT(DISTINCT cluster_id) FROM {escape_identifier(clusters_tbl)}").fetchone()  # noqa: S608
            return (int(c_row[0]) if c_row and c_row[0] else 0), clusters_mv
    return 0, None


@router.get("/predict/status", response_model=PredictStatusResponse)
def get_predict_status(store: ProjectStore = Depends(get_current_store)) -> PredictStatusResponse:
    mv_obj = store.get_active_or_latest_model()
    active_ver = mv_obj.version if mv_obj else None
    active_snap = snapshot_model_for_cluster_cache(mv_obj)
    pool_ready = _is_pool_ready(store, active_ver)
    scored_pairs_count, model_version = _resolve_scored_status(store, active_ver)
    clusters_count, clusters_mv = _resolve_clusters_status(store, active_snap)
    return PredictStatusResponse(
        model_version=model_version,
        clusters_model_version=clusters_mv,
        scored_pairs_count=scored_pairs_count,
        clusters_count=clusters_count,
        pool_ready=pool_ready,
        full_ready=scored_pairs_count > 0,
    )


def _inspect_scored_preview_source(
    con: DuckCon, scored_tbl: str | None, target_files: Sequence[Path]
) -> tuple[int, list[str]]:
    if scored_tbl is not None:
        cnt = con.execute(f"SELECT COUNT(*) FROM {escape_identifier(scored_tbl)}").fetchone()  # noqa: S608
        return (int(cnt[0]) if cnt else 0), describe_cols(con, scored_tbl)
    total = 0
    seen: dict[str, None] = {}
    for tf in target_files:
        meta = pq.read_metadata(tf)
        total += int(meta.num_rows)
        for name in meta.schema.to_arrow_schema().names:
            seen.setdefault(name, None)
    return total, list(seen)


@router.get("/predict/pairs", response_model=PairsPreviewResponse, response_class=CustomORJSONResponse)
def preview_scored_pairs(
    model_version: Annotated[str | None, Query(description="Model version filter")] = None,
    limit: Annotated[int, Query(ge=1, le=1000, description="Max rows to return")] = 50,
    offset: Annotated[int, Query(ge=0, le=2_147_483_647, description="Row offset")] = 0,
    use_beta_calibration: Annotated[
        bool, Query(description="Apply persisted Beta calibration probabilities when available")
    ] = False,
    store: ProjectStore = Depends(get_current_store),
) -> PairsPreviewResponse:
    if offset > 10_000:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "SORTED_OFFSET_CAP_EXCEEDED",
            f"Sorted pagination offset ({offset}) cannot exceed 10000 rows (P-08).",
            "Filter the dataset or use an unsorted preview for offsets > 10,000.",
        )
    mv_obj = store.get_active_or_latest_model()
    effective_ver = model_version or (mv_obj.version if mv_obj else None)
    fallback_any = effective_ver is None
    target_files = find_scored_parquets(store, effective_ver, fallback_any=fallback_any)
    paths = [p.as_posix() for p in target_files]
    scored_tbl: str | None = None
    if not target_files:
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            src = find_scored_source_for_con(con, store, effective_ver, fallback_any=fallback_any)
        if src is None or src.startswith("read_parquet"):
            return PairsPreviewResponse(model_version=effective_ver, rows=[], total=0, offset=offset, limit=limit)
        scored_tbl = src.strip('"')
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        try:
            from_table = scored_tbl is not None
            q_tbl = escape_identifier(scored_tbl) if scored_tbl else '"scored_pairs"'
            total, raw_cols = _inspect_scored_preview_source(con, scored_tbl, target_files)
            cols = [c.lower() for c in raw_cols]
            pref_uid = preferred_uid_from_cfg(store.read_config())
            l_col = resolve_pair_id_col(raw_cols, "l", preferred_uid=pref_uid)
            r_col = resolve_pair_id_col(raw_cols, "r", preferred_uid=pref_uid)
            if not l_col or not r_col or total == 0:
                return PairsPreviewResponse(
                    model_version=effective_ver,
                    rows=[],
                    total=0 if (not l_col or not r_col) else total,
                    offset=offset,
                    limit=limit,
                )
            id_l, id_r = escape_identifier(l_col), escape_identifier(r_col)
            w_expr = escape_identifier("match_weight") if "match_weight" in cols else "0.0"
            p_expr = (
                escape_identifier("match_probability")
                if "match_probability" in cols
                else (escape_identifier("probability") if "probability" in cols else "0.5")
            )
            w_fin = f"CASE WHEN isfinite(CAST({w_expr} AS DOUBLE)) THEN CAST({w_expr} AS DOUBLE) ELSE NULL END"
            p_fin = f"CASE WHEN isfinite(CAST({p_expr} AS DOUBLE)) THEN LEAST(1.0, GREATEST(0.0, CAST({p_expr} AS DOUBLE))) ELSE NULL END"
            p_fallback = (
                f"CASE WHEN {w_fin} IS NOT NULL "
                f"THEN 1.0 / (1.0 + POW(2.0, -LEAST(60.0, GREATEST(-60.0, {w_fin})))) ELSE 0.5 END"
            )
            sl_expr = (
                f"CAST({escape_identifier('source_dataset_l')} AS VARCHAR)" if "source_dataset_l" in cols else "NULL"
            )
            sr_expr = (
                f"CAST({escape_identifier('source_dataset_r')} AS VARCHAR)" if "source_dataset_r" in cols else "NULL"
            )
            cal_expr = (
                f"CASE WHEN isfinite(CAST({escape_identifier('calibrated_probability')} AS DOUBLE)) "
                f"THEN LEAST(1.0, GREATEST(0.0, CAST({escape_identifier('calibrated_probability')} AS DOUBLE))) "
                f"ELSE NULL::DOUBLE END"
                if "calibrated_probability" in cols
                else "NULL::DOUBLE"
            )
            source_from, params = (
                (q_tbl, [int(limit), int(offset)])
                if from_table
                else ("read_parquet(?, union_by_name=true)", [paths, int(limit), int(offset)])
            )
            rel = con.execute(
                f"SELECT {id_l} AS join_key_l, {id_r} AS join_key_r, COALESCE({w_fin}, 0.0) AS match_weight, COALESCE({p_fin}, {p_fallback}) AS match_probability, {sl_expr} AS source_dataset_l, {sr_expr} AS source_dataset_r, {cal_expr} AS calibrated_probability FROM {source_from} ORDER BY {w_fin} DESC NULLS LAST, join_key_l ASC, join_key_r ASC, source_dataset_l ASC NULLS FIRST, source_dataset_r ASC NULLS FIRST LIMIT ? OFFSET ?",  # noqa: S608
                params,
            )
            arrow_rows = (
                rel.to_arrow_table().to_pylist()
                if hasattr(rel, "to_arrow_table")
                else rel.fetch_arrow_table().to_pylist()
            )
            cal_probs = compute_preview_calibrated_probs(
                store, effective_ver, arrow_rows, use_beta_calibration=use_beta_calibration
            )
            rows = [
                ScoredPairPreviewItem(
                    join_key_l=r["join_key_l"],
                    join_key_r=r["join_key_r"],
                    match_weight=float(r["match_weight"]),
                    match_probability=float(r["match_probability"]),
                    source_dataset_l=r.get("source_dataset_l"),
                    source_dataset_r=r.get("source_dataset_r"),
                    calibrated_probability=cal_p,
                )
                for r, cal_p in zip(arrow_rows, cal_probs, strict=True)
            ]
            return PairsPreviewResponse(model_version=effective_ver, rows=rows, total=total, offset=offset, limit=limit)
        except Exception as e:
            raise prob(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                "SCORED_PAIRS_QUERY_FAILED",
                f"Failed to query scored pairs: {e}",
                "Ensure scored pairs parquet files or table are valid and not corrupted.",
            ) from e


@router.post("/predict/score-pair", response_model=ScoredPairPreviewItem, response_class=CustomORJSONResponse)
def score_pair_preview(
    req: ScorePairRequest, store: ProjectStore = Depends(get_current_store)
) -> ScoredPairPreviewItem:
    return score_single_pair_preview(req, store)
