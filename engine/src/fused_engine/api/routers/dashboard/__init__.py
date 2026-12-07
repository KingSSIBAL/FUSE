"""Dashboard router: KPIs, diagnostic curves, cluster metrics, errors, reports, and model comparisons."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status

from fused_engine.api.deps import get_current_store, get_model_version, lookup_model_version, prob, verify_token
from fused_engine.api.routers.dashboard.kpis import _compute_kpis_on_cursor, _open_duckdb_with_tables
from fused_engine.api.routers.dashboard_curves import (
    ClusterModelSnapshot,
    build_cluster_metrics_response,
    holdout_curves,
    resolve_cached_cluster_metrics,
    resolve_version_clusters_table,
    snapshot_model_for_cluster_cache,
    training_label_curves,
    truth_curves_fallback,
)
from fused_engine.api.routers.dashboard_holdout import (
    EvalModeParam,
    HoldoutEvalContext,
    collect_dashboard_errors,
    compute_holdout_evaluation,
    compute_metrics_from_sqlite_labels,
    compute_source_row_counts,
    has_blind_locked_holdout_round,
    load_sqlite_label_rows,
    normalize_eval_mode,
    query_benchmark_errors,
    raise_known_truth_error,
    resolve_holdout_evaluation_context,
    resolve_single_holdout_src,
    sqlite_labels_predictions_sql,
    store_source_row_counts,
)
from fused_engine.api.routers.dashboard_report import (
    build_holdout_summary,
    build_report_lineage,
    maybe_write_report_dest,
    render_markdown_report,
    render_offline_html_report,
    resolve_report_holdout_contexts,
)
from fused_engine.api.routers.dashboard_stats import (
    compute_ht_f1_ci95_bounds,
    compute_ht_manski_f1_bounds,
    compute_ht_precision_recall_ci95,
    compute_model_metric_deltas,
    fbeta,
    ht_linearized_f1_variance,
    ht_linearized_precision_variance,
    ht_linearized_recall_variance,
)
from fused_engine.cluster.runner import verify_truth_cluster_cardinality
from fused_engine.errors import FuseProblemError
from fused_engine.schemas import (
    BenchmarkErrorPair,
    BenchmarkErrorsResponse,
    DashboardCurvesResponse,
    ModelComparisonResponse,
)
from fused_engine.schemas.review_outputs import (
    ClusterMetricsDetailResponse,
    DashboardKpisResponse,
    EvaluationReportResponse,
)
from fused_engine.sqlutil import resolve_link_type
from fused_engine.storage.store import ProjectStore
from fused_engine.training import compute_model_parameter_diffs

if TYPE_CHECKING:
    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.models import ModelVersion

__all__ = [
    "ClusterModelSnapshot",
    "EvalModeParam",
    "HoldoutEvalContext",
    "compare_models",
    "compute_holdout_evaluation",
    "compute_ht_f1_ci95_bounds",
    "compute_ht_manski_f1_bounds",
    "compute_ht_precision_recall_ci95",
    "compute_metrics_from_sqlite_labels",
    "compute_source_row_counts",
    "fbeta",
    "get_cluster_metrics",
    "get_dashboard_curves",
    "get_dashboard_errors",
    "get_dashboard_kpis",
    "get_evaluation_report",
    "has_blind_locked_holdout_round",
    "ht_linearized_f1_variance",
    "ht_linearized_precision_variance",
    "ht_linearized_recall_variance",
    "load_sqlite_label_rows",
    "normalize_eval_mode",
    "query_benchmark_errors",
    "resolve_cached_cluster_metrics",
    "resolve_holdout_evaluation_context",
    "router",
    "snapshot_model_for_cluster_cache",
    "sqlite_labels_predictions_sql",
    "verify_truth_cluster_cardinality",
]

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/dashboard", tags=["Dashboard"], dependencies=[Depends(verify_token)])


@router.get("/kpis", response_model=DashboardKpisResponse)
def get_dashboard_kpis(
    model_version: Annotated[str | None, Query()] = None,
    store: ProjectStore = Depends(get_current_store),
    *,
    evaluation_mode: Annotated[EvalModeParam | None, Query()] = None,
    holdout_round_id: Annotated[str | None, Query()] = None,
) -> DashboardKpisResponse:
    mode, rid = normalize_eval_mode(evaluation_mode, holdout_round_id)
    cfg = store.read_config()
    with store.get_sqlite_session() as session, _open_duckdb_with_tables(store, cfg) as (con, input_tables):
        mv = get_model_version(session, model_version)
        cur_rc = (
            compute_source_row_counts(con, cfg, store, input_tables=input_tables)
            if mode in ("holdout", "auto")
            else None
        )
        holdout_ctx = (
            resolve_holdout_evaluation_context(
                session,
                holdout_round_id=rid,
                mv_blocking_hash=mv.blocking_hash if mv else None,
                cur_row_counts=cur_rc,
                skip_stale=(mode == "auto"),
            )
            if mode in ("holdout", "auto")
            else None
        )
        resp, _, _ = _compute_kpis_on_cursor(con, store, session, cfg, input_tables, mv, mode, holdout_ctx)
        return resp


@router.get("/curves", response_model=DashboardCurvesResponse)
def get_dashboard_curves(
    model_version: Annotated[str | None, Query()] = None,
    store: ProjectStore = Depends(get_current_store),
    *,
    evaluation_mode: Annotated[EvalModeParam | None, Query()] = None,
    holdout_round_id: Annotated[str | None, Query()] = None,
) -> DashboardCurvesResponse:
    mode, rid = normalize_eval_mode(evaluation_mode, holdout_round_id)
    with store.get_sqlite_session() as session:
        mv = get_model_version(session, model_version)
        cur_rc = store_source_row_counts(store) if mode in ("holdout", "auto") else None
        holdout_ctx = (
            resolve_holdout_evaluation_context(
                session,
                holdout_round_id=rid,
                mv_blocking_hash=mv.blocking_hash if mv else None,
                cur_row_counts=cur_rc,
                skip_stale=(mode == "auto"),
            )
            if mode in ("holdout", "auto")
            else None
        )
        if mode in ("holdout", "auto") and (ho_resp := holdout_curves(store, mv, holdout_ctx, mode)) is not None:
            return ho_resp
        mv_ver, mv_lsid = (mv.version, mv.label_set_id) if mv else (None, None)
        if mode != "training" and (truth_curves := truth_curves_fallback(store, mv_ver)) is not None:
            return truth_curves
        if (lbl_curves := training_label_curves(store, session, mv, mv_ver, mv_lsid)) is not None:
            return lbl_curves
    return DashboardCurvesResponse()


def _resolve_cluster_metrics_dict(
    store: ProjectStore, con: DuckCon | None, mv_ver: str | None, mv_snap: ClusterModelSnapshot | None
) -> dict[str, Any]:
    raw_cm = mv_snap.metrics_json.get("cluster_metrics") if mv_snap is not None else None
    cm = dict(raw_cm) if isinstance(raw_cm, Mapping) else {}
    if con is None:
        return cm
    try:
        if tbl_name := resolve_version_clusters_table(con, mv_ver):
            return resolve_cached_cluster_metrics(store, con, tbl_name, mv_snap)
    except Exception:
        logger.debug("Failed to query cluster metrics from DuckDB", exc_info=True)
    return cm


@router.get("/cluster-metrics", response_model=ClusterMetricsDetailResponse)
def get_cluster_metrics(
    model_version: str | None = Query(None), store: ProjectStore = Depends(get_current_store)
) -> ClusterMetricsDetailResponse:
    with store.get_sqlite_session() as session:
        mv = get_model_version(session, model_version)
        mv_snap = snapshot_model_for_cluster_cache(mv)
        mv_ver = mv.version if mv else model_version
    with contextlib.ExitStack() as stack:
        con: Any = None
        with contextlib.suppress(Exception):
            con = stack.enter_context(contextlib.closing(store.get_duckdb_cursor()))
        return build_cluster_metrics_response(_resolve_cluster_metrics_dict(store, con, mv_ver, mv_snap))


@router.get("/compare-models", response_model=ModelComparisonResponse)
def compare_models(
    left_version: str = Query(...), right_version: str = Query(...), store: ProjectStore = Depends(get_current_store)
) -> ModelComparisonResponse:
    with store.get_sqlite_session() as session:
        left = lookup_model_version(session, left_version)
        right = lookup_model_version(session, right_version)
        if left is None or right is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model version not found")
        deltas = compute_model_metric_deltas(left, right)
        return ModelComparisonResponse(
            left_version=left.version,
            right_version=right.version,
            metric_deltas=deltas,
            parameter_diffs=compute_model_parameter_diffs(left.settings_json, right.settings_json),
        )


@router.get("/errors", response_model=BenchmarkErrorsResponse)
def get_dashboard_errors(
    model_version: Annotated[str | None, Query()] = None,
    store: ProjectStore = Depends(get_current_store),
    *,
    evaluation_mode: Annotated[EvalModeParam | None, Query()] = None,
    holdout_round_id: Annotated[str | None, Query()] = None,
) -> BenchmarkErrorsResponse:
    mode, rid = normalize_eval_mode(evaluation_mode, holdout_round_id)
    error_pairs: list[BenchmarkErrorPair] = []
    total_errors = 0
    cfg = store.read_config()
    with store.get_sqlite_session() as session:
        mv = get_model_version(session, model_version)
        mv_ver = mv.version if mv else None
        ver_id = mv_ver or "active"
        if has_blind_locked_holdout_round(session):
            raise prob(
                status.HTTP_409_CONFLICT,
                "HOLDOUT_BLIND_LOCKED",
                "Error drill-down is locked while a blind holdout round is in progress.",
                "Complete or abort the active holdout review round first.",
            )
        try:
            with contextlib.closing(store.get_duckdb_cursor()) as con:
                cur_rc = compute_source_row_counts(con, cfg, store) if mode in ("holdout", "auto") else None
                holdout_ctx = (
                    resolve_holdout_evaluation_context(
                        session,
                        holdout_round_id=rid,
                        mv_blocking_hash=mv.blocking_hash if mv else None,
                        cur_row_counts=cur_rc,
                        skip_stale=(mode == "auto"),
                    )
                    if mode in ("holdout", "auto")
                    else None
                )
                threshold_w = float(mv.threshold_weight) if mv and mv.threshold_weight is not None else 0.0
                error_pairs, total_errors = collect_dashboard_errors(
                    con,
                    store,
                    session,
                    mv,
                    mv_ver,
                    threshold_w,
                    mode,
                    holdout_ctx,
                    cfg=cfg,
                    verify_fn=verify_truth_cluster_cardinality,
                )
        except (FuseProblemError, HTTPException):
            raise
        except ValueError as e:
            raise_known_truth_error(e)
            logger.debug("Failed computing ground-truth error pairs: %s", e)
        except Exception as e:
            logger.debug("Failed computing ground-truth error pairs: %s", e)
    return BenchmarkErrorsResponse(run_id=ver_id, total_errors=total_errors, errors=error_pairs)


def _ensure_report_not_blind_locked(blind_locked: bool, include_error_pairs: bool | None) -> None:
    if blind_locked and include_error_pairs is True:
        raise prob(
            status.HTTP_409_CONFLICT,
            "HOLDOUT_BLIND_LOCKED",
            "Evaluation error pairs are locked while a blind holdout round is in progress.",
            "Complete or abort the active holdout review round, or request aggregate metrics without include_error_pairs.",
        )


def _collect_report_errors_safe(
    con: DuckCon | None,
    store: ProjectStore,
    session: Any,
    mv: ModelVersion | None,
    mv_ver: str | None,
    threshold_w: float,
    mode: str,
    err_ho_ctx: HoldoutEvalContext | None,
    cfg: Mapping[str, Any],
    precomputed_ho_errors: tuple[list[BenchmarkErrorPair], int] | None,
) -> tuple[list[BenchmarkErrorPair], int]:
    if con is None:
        return [], 0
    with contextlib.suppress(Exception):
        return collect_dashboard_errors(
            con,
            store,
            session,
            mv,
            mv_ver,
            threshold_w,
            mode,
            err_ho_ctx,
            cfg=cfg,
            precomputed_ho_errors=precomputed_ho_errors,
            verify_fn=verify_truth_cluster_cardinality,
        )
    return [], 0


@router.get("/report", response_model=EvaluationReportResponse)
def get_evaluation_report(
    model_version: Annotated[str | None, Query()] = None,
    store: ProjectStore = Depends(get_current_store),
    *,
    evaluation_mode: Annotated[EvalModeParam | None, Query()] = None,
    holdout_round_id: Annotated[str | None, Query()] = None,
    include_error_pairs: Annotated[bool | None, Query()] = None,
    destination_path: Annotated[str | None, Query()] = None,
    format: Annotated[Literal["html", "md"] | None, Query()] = None,
) -> EvaluationReportResponse:
    mode, rid = normalize_eval_mode(evaluation_mode, holdout_round_id)
    cfg = store.read_config()
    with store.get_sqlite_session() as session, _open_duckdb_with_tables(store, cfg) as (con, input_tables):
        mv = get_model_version(session, model_version)
        blind_locked = has_blind_locked_holdout_round(session)
        _ensure_report_not_blind_locked(blind_locked, include_error_pairs)
        cur_rc = compute_source_row_counts(con, cfg, store, input_tables=input_tables)
        holdout_ctx, err_ho_ctx = resolve_report_holdout_contexts(
            session, mode, rid, mv.blocking_hash if mv else None, cur_rc
        )
        kpi_ho_ctx = err_ho_ctx if mode in ("holdout", "auto") else None
        mv_snap = snapshot_model_for_cluster_cache(mv)
        mv_ver = mv.version if mv else model_version
        cm_dict = _resolve_cluster_metrics_dict(store, con, mv_ver, mv_snap)
        need_errs = not blind_locked and include_error_pairs is not False
        kpis, kpi_ho_m, kpi_ho_errs = _compute_kpis_on_cursor(
            con,
            store,
            session,
            cfg,
            input_tables,
            mv,
            mode,
            kpi_ho_ctx,
            mv_snap=mv_snap,
            precomputed_cm=cm_dict,
            include_ho_errors=need_errs,
        )
        threshold_w = float(mv.threshold_weight) if mv and mv.threshold_weight is not None else 0.0
        error_pairs, total_errors = (
            _collect_report_errors_safe(
                con, store, session, mv, mv.version if mv else None, threshold_w, mode, err_ho_ctx, cfg, kpi_ho_errs
            )
            if need_errs
            else ([], 0)
        )
        single_src = resolve_single_holdout_src(con, cfg, input_tables=input_tables)
        shared_ho_m = kpi_ho_m if holdout_ctx is kpi_ho_ctx else None
        ho_summary = (
            None
            if blind_locked
            else build_holdout_summary(
                store,
                mv,
                cfg,
                holdout_ctx,
                threshold_w,
                con=con,
                precomputed_metrics=shared_ho_m,
                single_src=single_src,
            )
        )
    cm = build_cluster_metrics_response(cm_dict)
    lineage = build_report_lineage(cfg, mv, threshold_w)
    generated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    project_name = str(cfg.get("name") or "FUSE Project")
    link_mode = resolve_link_type(dict(cfg), len(cfg.get("sources") or ()))
    md_rep = render_markdown_report(
        generated_at, project_name, link_mode, kpis, cm, ho_summary, lineage, total_errors, blind_locked
    )
    html_rep = render_offline_html_report(
        generated_at, project_name, link_mode, kpis, cm, ho_summary, lineage, error_pairs, blind_locked
    )
    maybe_write_report_dest(destination_path, format, html_rep, md_rep, store)
    return EvaluationReportResponse(
        generated_at=generated_at,
        project_name=project_name,
        link_mode=link_mode,
        active_model_version=kpis.active_model_version,
        evaluation_source=kpis.evaluation_source,
        blind_holdout_locked=blind_locked,
        kpis=kpis,
        cluster_metrics=cm,
        holdout_metrics=ho_summary,
        lineage=lineage,
        total_errors=total_errors,
        error_pairs=error_pairs,
        markdown_report=md_rep,
        html_report=html_rep,
    )
