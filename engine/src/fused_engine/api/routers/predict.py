"""Predict router: preflight estimation, prediction scoring, clustering, and pairs preview."""

from __future__ import annotations

import contextlib
import math
import re
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import duckdb
import pyarrow.parquet as pq
from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import func, select

from fused_engine.api.deps import (
    find_scored_parquets,
    get_current_store,
    lookup_model_version,
    preferred_uid_from_cfg,
    prob,
    verify_token,
)
from fused_engine.api.responses import CustomORJSONResponse
from fused_engine.api.routers.dashboard import (
    ClusterModelSnapshot,
    resolve_cached_cluster_metrics,
    snapshot_model_for_cluster_cache,
)
from fused_engine.blocking import extract_rule_sql, is_rule_enabled
from fused_engine.cluster.runner import run_cluster_job
from fused_engine.jobs.manager import job_manager
from fused_engine.predict import estimate_predict_resources, run_predict_job
from fused_engine.schemas import (
    ClusterRequest,
    JobSubmitResponse,
    PairsPreviewResponse,
    PredictRequest,
    PredictStatusResponse,
    PreflightRequest,
    PreflightResponse,
    ScoredPairPreviewItem,
)
from fused_engine.sqlutil import (
    count_table_rows,
    describe_cols,
    escape_identifier,
    is_valid_parquet,
    resolve_active_clusters_table,
    resolve_input_tables,
    resolve_link_type,
    resolve_pair_id_col,
    table_exists,
)
from fused_engine.storage.models import Job, JobCheckpoint, canonical_model_version_id, version_variants
from fused_engine.storage.store import ProjectStore, find_scored_source_for_con

if TYPE_CHECKING:
    from collections.abc import Sequence

router = APIRouter(tags=["Predict"], dependencies=[Depends(verify_token)])
_PREFLIGHT_EXACT_EDGE_LIMIT = 500_000
_BULK_SCORE_FLOOR_WARNING = (
    "Bulk scoring prunes pairs below -4.0; re-run Predict & Cluster at this threshold for exact counts."
)
_PREFLIGHT_LOCK = threading.Lock()
_ACTIVE_PREFLIGHT_CURSORS: dict[int, Any] = {}


def _swap_preflight_cursor(store_key: int, con: Any) -> None:
    with _PREFLIGHT_LOCK:
        prev = _ACTIVE_PREFLIGHT_CURSORS.get(store_key)
        _ACTIVE_PREFLIGHT_CURSORS[store_key] = con
    if prev is not None and prev is not con:
        with contextlib.suppress(Exception):
            prev.interrupt()


def _release_preflight_cursor(store_key: int, con: Any) -> None:
    with _PREFLIGHT_LOCK:
        if _ACTIVE_PREFLIGHT_CURSORS.get(store_key) is con:
            _ACTIVE_PREFLIGHT_CURSORS.pop(store_key, None)


def _check_finite(val: float | None, code: str, label: str, *, prob_bounds: bool = False) -> None:
    if val is not None and (math.isnan(val) or math.isinf(val) or (prob_bounds and not (0.0 <= val <= 1.0))):
        raise prob(
            status.HTTP_400_BAD_REQUEST, code, f"Invalid {label} '{val}'.", f"Provide a valid finite value for {label}."
        )


def _disk_free_bytes(store: ProjectStore) -> int:
    check_path = store.project_dir if (not store.in_memory and store.project_dir.exists()) else Path.cwd()
    with contextlib.suppress(Exception):
        u: Any = shutil.disk_usage(check_path)
        return int(u.free if hasattr(u, "free") else (u[2] if isinstance(u, (tuple, list)) and len(u) >= 3 else u))
    return 10 * 1024 * 1024 * 1024


def _scored_endpoint_sql(con: Any, scored_tbl: str, cfg: dict[str, Any]) -> tuple[str, str, str]:
    quoted = escape_identifier(scored_tbl)
    pref_uid = preferred_uid_from_cfg(cfg)
    s_col_list = describe_cols(con, scored_tbl)
    s_lmap = {c.lower(): c for c in s_col_list}
    q_l = escape_identifier(
        resolve_pair_id_col(s_col_list, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l"
    )
    q_r = escape_identifier(
        resolve_pair_id_col(s_col_list, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r"
    )
    if "source_dataset_l" in s_lmap and "source_dataset_r" in s_lmap:
        sl, sr = escape_identifier(s_lmap["source_dataset_l"]), escape_identifier(s_lmap["source_dataset_r"])
        uid_l = f"CASE WHEN {sl} IS NOT NULL THEN CAST({sl} AS VARCHAR) || ':' || CAST({q_l} AS VARCHAR) ELSE CAST({q_l} AS VARCHAR) END"
        uid_r = f"CASE WHEN {sr} IS NOT NULL THEN CAST({sr} AS VARCHAR) || ':' || CAST({q_r} AS VARCHAR) ELSE CAST({q_r} AS VARCHAR) END"
    else:
        uid_l, uid_r = f"CAST({q_l} AS VARCHAR)", f"CAST({q_r} AS VARCHAR)"
    return quoted, uid_l, uid_r


def _total_input_nodes(
    con: Any, store: ProjectStore, input_tables_map: dict[str, str], quoted: str, uid_l: str, uid_r: str, *, fast: bool
) -> int:
    total_nodes = 0
    for in_tbl in input_tables_map.values():
        with contextlib.suppress(Exception):
            total_nodes += count_table_rows(con, in_tbl, store)
    if total_nodes == 0:
        with contextlib.suppress(Exception):
            q = (
                f"SELECT approx_count_distinct(uid) FROM (SELECT unnest([{uid_l}, {uid_r}]) AS uid FROM {quoted}) WHERE uid IS NOT NULL"  # noqa: S608
                if fast
                else f"SELECT COUNT(DISTINCT uid) FROM (SELECT {uid_l} AS uid FROM {quoted} UNION ALL SELECT {uid_r} AS uid FROM {quoted})"  # noqa: S608
            )
            ur = con.execute(q).fetchone()
            total_nodes = int(ur[0]) if ur and ur[0] is not None else 0
    return total_nodes


def _estimate_scored_threshold(
    con: Any,
    store: ProjectStore,
    input_tables_map: dict[str, str],
    scored_tbl: str,
    thresh_val: float,
    cfg: dict[str, Any] | None = None,
) -> tuple[int, int, int]:
    quoted, uid_l, uid_r = _scored_endpoint_sql(con, scored_tbl, cfg if cfg is not None else store.read_config())
    pairs_row = con.execute(f"SELECT COUNT(*) FROM {quoted} WHERE match_weight >= ?", [thresh_val]).fetchone()  # noqa: S608
    est_pairs = int(pairs_row[0] or 0) if pairs_row else 0
    fast = est_pairs > _PREFLIGHT_EXACT_EDGE_LIMIT
    total_nodes = _total_input_nodes(con, store, input_tables_map, quoted, uid_l, uid_r, fast=fast)
    if est_pairs == 0:
        return 0, 0, total_nodes
    if fast:
        row = con.execute(
            f"SELECT approx_count_distinct(u) FROM (SELECT unnest([{uid_l}, {uid_r}]) AS u FROM {quoted} WHERE match_weight >= ? AND {uid_l} != {uid_r}) WHERE u IS NOT NULL",  # noqa: S608
            [thresh_val],
        ).fetchone()
        active_cnt = int(row[0] or 0) if row else 0
        if total_nodes > 0:
            active_cnt = min(active_cnt, total_nodes)
        est_clusters = 0 if active_cnt == 0 else max(1, round(active_cnt / 2))
    else:
        stat_row = con.execute(
            f"WITH RECURSIVE raw_edges AS (SELECT {uid_l} AS u, {uid_r} AS v FROM {quoted} WHERE match_weight >= ?), "  # noqa: S608
            "dedup_edges AS (SELECT LEAST(u, v) AS u, GREATEST(u, v) AS v FROM raw_edges WHERE u != v GROUP BY 1, 2), "
            "sym_edges AS (SELECT u AS src, v AS dst FROM dedup_edges UNION ALL SELECT v AS src, u AS dst FROM dedup_edges), "
            "comp(n, c) USING KEY (n) AS (SELECT src AS n, MIN(LEAST(src, dst)) AS c FROM sym_edges GROUP BY src UNION "
            "SELECT e.dst AS n, MIN(w.c) AS c FROM comp w JOIN sym_edges e ON w.n = e.src JOIN recurring.comp cur ON e.dst = cur.n WHERE w.c < cur.c GROUP BY e.dst) "
            "SELECT (SELECT COUNT(*) FROM comp), (SELECT COUNT(DISTINCT c) FROM comp)",
            [thresh_val],
        ).fetchone()
        active_cnt, approx_c = (int(stat_row[0] or 0), int(stat_row[1] or 0)) if stat_row else (0, 0)
        est_clusters = 0 if active_cnt == 0 else max(1, approx_c)
    return est_pairs, est_clusters, max(0, (total_nodes or active_cnt) - active_cnt)


def _resolve_preflight_scored_table(
    store: ProjectStore, cfg: dict[str, Any], existing: set[str], req_ver: str | None
) -> str | None:
    if not req_ver:
        return "scored_pairs" if "scored_pairs" in existing else None
    mv_obj = store.get_active_or_latest_model()
    active_ver = (
        mv_obj.version if mv_obj else (str(cfg["active_model_version"]) if cfg.get("active_model_version") else None)
    )
    variants = version_variants(req_ver)
    cands = [f"scored_{v}" for v in variants]
    if active_ver is not None and not set(variants).isdisjoint(version_variants(active_ver)):
        cands.append("scored_pairs")
    return next((c for c in cands if c in existing), None)


def _evaluate_preflight(con: Any, store: ProjectStore, req: PreflightRequest, disk_free: int) -> PreflightResponse:
    cfg = store.read_config()
    if not (input_tables_map := resolve_input_tables(con, cfg)):
        raise prob(
            status.HTTP_409_CONFLICT,
            "NO_INPUT_TABLES",
            "No input tables configured for prediction preflight",
            "Configure at least one input source table before running preflight.",
        )
    rules = [r for r in (cfg.get("blocking") or []) if is_rule_enabled(r) and extract_rule_sql(r).strip()]
    existing = {
        str(r[0])
        for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()
    }
    scored_tbl = _resolve_preflight_scored_table(store, cfg, existing, req.model_version)
    if req.threshold_match_weight is not None and scored_tbl is not None:
        thresh_val = float(req.threshold_match_weight)
        try:
            est_pairs, est_clusters, est_singletons = _estimate_scored_threshold(
                con, store, input_tables_map, scored_tbl, thresh_val, cfg=cfg
            )
        except duckdb.InterruptException:
            raise
        except Exception as e:
            raise prob(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "THRESHOLD_EVALUATION_FAILED",
                f"Failed evaluating threshold estimate on scored pairs: {e}",
                "Check the scored pairs table structure or configure blocking rules.",
            ) from e
        return PreflightResponse(
            estimated_pairs=est_pairs,
            estimated_disk_bytes=0,
            estimated_duration_s=0.0,
            disk_available_bytes=disk_free,
            is_feasible=True,
            warning=_BULK_SCORE_FLOOR_WARNING if thresh_val < -4.0 else None,
            estimated_clusters=est_clusters,
            estimated_singletons=est_singletons,
            pairs_above_threshold=est_pairs,
        )
    if not rules:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "NO_BLOCKING_RULES",
            "No blocking rules configured for prediction preflight",
            "Configure blocking rules or ensure scored pairs are available.",
        )
    est = estimate_predict_resources(
        con=con,
        input_tables=input_tables_map,
        rules=rules,
        sample_fraction=req.sample_fraction,
        project_dir=store.project_dir if not store.in_memory else None,
        disk_free_bytes=disk_free,
        store=store,
        link_type=resolve_link_type(cfg, len(input_tables_map)),
    )
    return PreflightResponse(
        estimated_pairs=est.estimated_pairs,
        estimated_disk_bytes=est.estimated_disk_bytes,
        estimated_duration_s=est.estimated_duration_s,
        disk_available_bytes=est.disk_available_bytes,
        is_feasible=est.is_feasible,
        warning=est.warning,
    )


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
    return JobSubmitResponse(
        job_id=job_manager.submit_job(
            store=store, kind="cluster", params=_normalize_threshold_params(req), runner=run_cluster_job
        ),
        message="Clustering and graph metrics queued",
    )


def _clusters_model_version(con: Any, clusters_tbl: str) -> str | None:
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
        store.set_table_count("scored_pairs", count)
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
    con: Any, scored_tbl: str | None, target_files: Sequence[Path]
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
            sl_expr = (
                f"CAST({escape_identifier('source_dataset_l')} AS VARCHAR)" if "source_dataset_l" in cols else "NULL"
            )
            sr_expr = (
                f"CAST({escape_identifier('source_dataset_r')} AS VARCHAR)" if "source_dataset_r" in cols else "NULL"
            )
            source_from, params = (
                (q_tbl, [int(limit), int(offset)])
                if from_table
                else ("read_parquet(?, union_by_name=true)", [paths, int(limit), int(offset)])
            )
            rel = con.execute(
                f"SELECT {id_l} AS join_key_l, {id_r} AS join_key_r, COALESCE(CAST({w_expr} AS DOUBLE), 0.0) AS match_weight, COALESCE(CAST({p_expr} AS DOUBLE), 0.5) AS match_probability, {sl_expr} AS source_dataset_l, {sr_expr} AS source_dataset_r FROM {source_from} ORDER BY match_weight DESC LIMIT ? OFFSET ?",  # noqa: S608
                params,
            )
            arrow_rows = (
                rel.to_arrow_table().to_pylist()
                if hasattr(rel, "to_arrow_table")
                else rel.fetch_arrow_table().to_pylist()
            )
            rows = [
                ScoredPairPreviewItem(
                    join_key_l=r["join_key_l"],
                    join_key_r=r["join_key_r"],
                    match_weight=float(r["match_weight"]),
                    match_probability=float(r["match_probability"]),
                    source_dataset_l=r.get("source_dataset_l"),
                    source_dataset_r=r.get("source_dataset_r"),
                )
                for r in arrow_rows
            ]
            return PairsPreviewResponse(model_version=effective_ver, rows=rows, total=total, offset=offset, limit=limit)
        except Exception as e:
            raise prob(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                "SCORED_PAIRS_QUERY_FAILED",
                f"Failed to query scored pairs: {e}",
                "Ensure scored pairs parquet files or table are valid and not corrupted.",
            ) from e
