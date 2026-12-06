"""Dashboard router: KPIs, diagnostic curves, cluster metrics, errors, reports, and model comparisons."""

from __future__ import annotations

import contextlib
import logging
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status

from fused_engine.api.deps import (
    get_current_store,
    get_model_version,
    lookup_model_version,
    mount_scored_table,
    prob,
    verify_token,
)
from fused_engine.api.routers.dashboard_curves import (
    ClusterModelSnapshot,
    build_cluster_metrics_response,
    collect_cluster_kpis,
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
    cfg_truth_link_type,
    collect_dashboard_errors,
    compute_holdout_evaluation,
    compute_kish_effective_n,
    compute_metrics_from_sqlite_labels,
    compute_source_row_counts,
    count_non_holdout_labels_sql,
    evaluate_clerical_kpis,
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
    build_round_history,
    maybe_write_report_dest,
    render_markdown_report,
    render_offline_html_report,
    resolve_report_holdout_contexts,
)
from fused_engine.api.routers.dashboard_stats import (
    build_ci95,
    compute_ht_f1_ci95_bounds,
    compute_ht_manski_f1_bounds,
    compute_ht_precision_recall_ci95,
    compute_model_metric_deltas,
    extract_holdout_bounds_and_cis,
    fbeta,
    ht_linearized_f1_variance,
    ht_linearized_precision_variance,
    ht_linearized_recall_variance,
    resolve_opt_threshold,
    safe_float,
)
from fused_engine.cluster.runner import (
    compute_bcubed_metrics,
    compute_pairwise_truth_metrics,
    resolve_truth_table_and_col,
    verify_truth_cluster_cardinality,
)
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
    EvaluationSourceKind,
    OasisActiveInferenceMetrics,
)
from fused_engine.sqlutil import describe_cols, resolve_input_tables, resolve_link_type
from fused_engine.storage.models import LabelSet, ModelVersion
from fused_engine.storage.store import ProjectStore
from fused_engine.training import compute_model_parameter_diffs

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


def _apply_ground_truth_kpis(
    con: Any,
    cfg: dict[str, Any],
    metrics: dict[str, Any],
    truth_tbl: str,
    truth_col: str,
    clusters_tbl: str | None,
    scored_tbl: str | None,
    threshold_w: float,
    has_saved_tw: bool,
) -> dict[str, Any]:
    verify_truth_cluster_cardinality(con, truth_tbl, truth_col=truth_col, link_type=cfg_truth_link_type(con, cfg))
    if clusters_tbl:
        metrics.update(
            compute_bcubed_metrics(
                con=con, clustered_table=clusters_tbl, truth_table=truth_tbl, truth_col=truth_col, cfg=cfg
            )
        )
    if scored_tbl:
        metrics.update(
            compute_pairwise_truth_metrics(
                con=con,
                scored_table=scored_tbl,
                truth_table=truth_tbl,
                truth_col=truth_col,
                threshold_weight=threshold_w if has_saved_tw else None,
                cfg=cfg,
            )
        )
    return metrics


def _should_clear_training_metrics(mode: str, truth_info: Any, cfg: Mapping[str, Any]) -> bool:
    if mode == "training" or truth_info is not None:
        return True
    return any(isinstance(s, dict) and s.get("truth_col") == "__none__" for s in cfg.get("sources", []))


def _is_ground_truth_ready(mode: str, truth_info: Any, clusters_tbl: str | None, scored_tbl: str | None) -> bool:
    return mode != "training" and truth_info is not None and bool(clusters_tbl or scored_tbl)


def _eval_holdout_for_kpis(
    con: Any,
    store: ProjectStore,
    mv: ModelVersion | None,
    cfg: Mapping[str, Any],
    holdout_ctx: HoldoutEvalContext,
    threshold_w: float,
    include_errors: bool,
) -> tuple[dict[str, float], tuple[list[BenchmarkErrorPair], int] | None]:
    _, ho_metrics, err_pairs, err_total = compute_holdout_evaluation(
        con, store, mv, cfg, holdout_ctx, threshold_w=threshold_w, include_errors=include_errors
    )
    return ho_metrics, ((err_pairs, err_total) if include_errors else None)


def _enrich_clerical_or_model_kpis(
    con: Any,
    store: ProjectStore,
    session: Any,
    cfg: dict[str, Any],
    mv: ModelVersion | None,
    metrics: dict[str, Any],
    threshold_w: float,
    mv_version: str | None,
    label_set_id: str | None,
    scored_src: str | None,
    *,
    clear_base: bool,
) -> tuple[dict[str, Any], str | None, int, EvaluationSourceKind]:
    if clear_base:
        metrics = {}
    lbl_cnt = count_non_holdout_labels_sql(session, cfg)
    if (
        lbl_cnt > 0
        and (
            cler_metrics := evaluate_clerical_kpis(
                con, store, session, mv, cfg, mv_version, label_set_id, threshold_w, scored_src
            )
        )
        is not None
    ):
        metrics.update(cler_metrics)
        return metrics, None, lbl_cnt, "clerical_labels"
    return metrics, None, lbl_cnt, ("model_metrics" if metrics else "none")


def _enrich_truth_or_label_kpis(
    con: Any,
    store: ProjectStore,
    session: Any,
    cfg: dict[str, Any],
    mv: ModelVersion | None,
    metrics: dict[str, Any],
    threshold_w: float,
    has_saved_tw: bool,
    mv_version: str | None,
    label_set_id: str | None,
    *,
    mode: str,
    holdout_ctx: HoldoutEvalContext | None,
    include_ho_errors: bool = False,
) -> tuple[
    dict[str, Any],
    str | None,
    int,
    EvaluationSourceKind,
    dict[str, float] | None,
    tuple[list[BenchmarkErrorPair], int] | None,
]:
    truth_info = resolve_truth_table_and_col(con, store, cfg=cfg)
    truth_col_name = truth_info[2] if truth_info is not None else None
    if mode == "holdout":
        if holdout_ctx is None or not holdout_ctx.rows:
            return {}, truth_col_name, 0, "none", None, None
        ho_m, ho_errs = _eval_holdout_for_kpis(con, store, mv, cfg, holdout_ctx, threshold_w, include_ho_errors)
        return ho_m, truth_col_name, len(holdout_ctx.rows), "holdout", ho_m, ho_errs
    clusters_tbl = resolve_version_clusters_table(con, mv_version)
    with mount_scored_table(con, store, mv_version) as (scored_tbl, scored_src):
        if _is_ground_truth_ready(mode, truth_info, clusters_tbl, scored_tbl) and truth_info is not None:
            gt_m = _apply_ground_truth_kpis(
                con, cfg, metrics, truth_info[0], truth_info[2], clusters_tbl, scored_tbl, threshold_w, has_saved_tw
            )
            return gt_m, truth_info[2], count_non_holdout_labels_sql(session, cfg), "ground_truth", None, None
        if mode == "auto" and holdout_ctx is not None and holdout_ctx.rows:
            ho_m, ho_errs = _eval_holdout_for_kpis(con, store, mv, cfg, holdout_ctx, threshold_w, include_ho_errors)
            return ho_m, None, len(holdout_ctx.rows), "holdout", ho_m, ho_errs
        m_out, tc_out, lc_out, es_out = _enrich_clerical_or_model_kpis(
            con,
            store,
            session,
            cfg,
            mv,
            metrics,
            threshold_w,
            mv_version,
            label_set_id,
            scored_src,
            clear_base=_should_clear_training_metrics(mode, truth_info, cfg),
        )
        return m_out, tc_out, lc_out, es_out, None, None


def _holdout_meta_for_kpis(
    mode: str, eval_source: EvaluationSourceKind, holdout_ctx: HoldoutEvalContext | None
) -> tuple[float | None, int, bool, str | None]:
    if holdout_ctx is None or (eval_source != "holdout" and mode != "holdout"):
        return None, 0, False, None
    return holdout_ctx.response_rate, holdout_ctx.n_unsure, holdout_ctx.stale, holdout_ctx.stale_reason


def _extract_oasis_metrics(metrics: Mapping[str, Any]) -> OasisActiveInferenceMetrics | None:
    if "oasis_f1" not in metrics:
        return None
    return OasisActiveInferenceMetrics(
        precision=safe_float(metrics.get("oasis_precision", 0.0)),
        recall=safe_float(metrics.get("oasis_recall", 0.0)),
        f1=safe_float(metrics.get("oasis_f1", 0.0)),
        tp=max(0.0, float(metrics.get("oasis_tp") or 0.0)),
        fp=max(0.0, float(metrics.get("oasis_fp") or 0.0)),
        fn=max(0.0, float(metrics.get("oasis_fn") or 0.0)),
        total_matches=max(0.0, float(metrics.get("oasis_total_matches") or 0.0)),
        sample_size=max(0, int(metrics.get("oasis_sample_size") or 0)),
        population_size=max(0, int(metrics.get("oasis_population_size") or 0)),
    )


def _assemble_kpis_response(
    session: Any,
    mv: ModelVersion | None,
    metrics: Mapping[str, Any],
    total_records: int,
    clusters_count: int,
    dup_rate: float,
    clusters_distribution: dict[str, int],
    active_truth_col: str | None,
    first_src_name: str | None,
    first_src_cols: list[str],
    label_count: int,
    eval_source: EvaluationSourceKind,
    threshold_w: float,
    has_saved_tw: bool,
    mode: str,
    holdout_ctx: HoldoutEvalContext | None,
    single_src: str | None,
) -> DashboardKpisResponse:
    prec = safe_float(metrics.get("precision", 0.0))
    rec = safe_float(metrics.get("recall", 0.0))
    f1_val = safe_float(metrics.get("f1", 0.0))
    raw_ci = metrics.get("f1_ci95")
    f1_ci = safe_float(raw_ci) if isinstance(raw_ci, (int, float)) and math.isfinite(float(raw_ci)) else None
    eff_n = (
        compute_kish_effective_n(holdout_ctx, single_src)
        if eval_source == "holdout"
        else (float(label_count) if label_count > 0 else None)
    )
    ls_obj = session.get(LabelSet, mv.label_set_id) if (mv and mv.label_set_id) else None
    ls_kind = "holdout" if eval_source == "holdout" else (str(ls_obj.kind) if ls_obj is not None else None)
    opt_tw, opt_prob = resolve_opt_threshold(metrics, threshold_w, has_saved_tw)
    resp_rate, n_unsure, ho_stale, ho_stale_reason = _holdout_meta_for_kpis(mode, eval_source, holdout_ctx)
    m_lo, m_hi, prec_ci, rec_ci = extract_holdout_bounds_and_cis(metrics, eval_source == "holdout", n_unsure)
    return DashboardKpisResponse(
        precision=prec,
        recall=rec,
        f1=f1_val,
        f1_ci95=f1_ci,
        f0_5=safe_float(metrics.get("f0_5", 0.0)) or safe_float(fbeta(prec, rec, 0.5)),
        f2=safe_float(metrics.get("f2", 0.0)) or safe_float(fbeta(prec, rec, 2.0)),
        mcc=safe_float(metrics.get("mcc", 0.0), min_val=-1.0, max_val=1.0),
        pr_auc=safe_float(metrics.get("pr_auc", 0.0)),
        b3_precision=safe_float(metrics.get("b3_precision", 0.0)),
        b3_recall=safe_float(metrics.get("b3_recall", 0.0)),
        b3_f1=safe_float(metrics.get("b3_f1", 0.0)),
        total_records=total_records,
        clusters_count=clusters_count,
        estimated_duplicate_rate=round(safe_float(dup_rate), 4),
        labels_count=label_count,
        active_model_version=mv.version if mv else None,
        truth_col=active_truth_col,
        source_name=first_src_name,
        source_columns=first_src_cols,
        clusters_distribution=clusters_distribution,
        evaluation_source=eval_source,
        label_set_kind=ls_kind,
        effective_sample_size=eff_n,
        ci_95=build_ci95(f1_val, f1_ci, metrics),
        optimal_threshold_weight=opt_tw,
        optimal_threshold_probability=opt_prob,
        round_history=build_round_history(session),
        response_rate=resp_rate,
        n_unsure=n_unsure,
        f1_manski_lower=m_lo,
        f1_manski_upper=m_hi,
        precision_ci_95=prec_ci,
        recall_ci_95=rec_ci,
        holdout_stale=ho_stale,
        holdout_stale_reason=ho_stale_reason,
        oasis_metrics=_extract_oasis_metrics(metrics),
    )


def _compute_kpis_on_cursor(
    con: Any,
    store: ProjectStore,
    session: Any,
    cfg: dict[str, Any],
    input_tables: dict[str, str],
    mv: ModelVersion | None,
    mode: str,
    holdout_ctx: HoldoutEvalContext | None,
    *,
    mv_snap: ClusterModelSnapshot | None = None,
    precomputed_cm: Mapping[str, Any] | None = None,
    include_ho_errors: bool = False,
) -> tuple[DashboardKpisResponse, dict[str, float] | None, tuple[list[BenchmarkErrorPair], int] | None]:
    mv_ver = mv.version if mv else None
    mv_lsid = mv.label_set_id if mv else None
    metrics: dict[str, Any] = dict(mv.metrics_json) if mv and mv.metrics_json else {}
    has_saved_tw = bool(mv and mv.threshold_weight is not None)
    threshold_w = float(mv.threshold_weight) if has_saved_tw and mv else 0.0
    total_records, clusters_count, dup_rate = 0, 0, 0.0
    clusters_distribution: dict[str, int] = {}
    active_truth_col: str | None = None
    first_src_name: str | None = None
    first_src_cols: list[str] = []
    label_count = -1
    eval_source: EvaluationSourceKind = "model_metrics" if metrics else "none"
    ho_metrics: dict[str, float] | None = None
    ho_errs: tuple[list[BenchmarkErrorPair], int] | None = None
    try:
        if con is not None:
            if input_tables:
                first_src_name, first_tbl = next(iter(input_tables.items()))
                first_src_cols = [c for c in describe_cols(con, first_tbl) if c != "__row"]
            snap = mv_snap if mv_snap is not None else snapshot_model_for_cluster_cache(mv)
            total_records, clusters_count, dup_rate, clusters_distribution = collect_cluster_kpis(
                con, input_tables, mv_ver, snap, precomputed_cm=precomputed_cm
            )
            metrics, active_truth_col, label_count, eval_source, ho_metrics, ho_errs = _enrich_truth_or_label_kpis(
                con,
                store,
                session,
                cfg,
                mv,
                metrics,
                threshold_w,
                has_saved_tw,
                mv_ver,
                mv_lsid,
                mode=mode,
                holdout_ctx=holdout_ctx,
                include_ho_errors=include_ho_errors,
            )
    except (FuseProblemError, HTTPException):
        raise
    except ValueError as e:
        raise_known_truth_error(e)
        logger.debug("Failed computing cluster/ground-truth metrics for dashboard: %s", e)
    except Exception as e:
        logger.debug("Failed computing cluster/ground-truth metrics for dashboard: %s", e)
    if label_count < 0:
        label_count = count_non_holdout_labels_sql(session, cfg) if mode != "holdout" else 0
    single_src = resolve_single_holdout_src(con, cfg, input_tables=input_tables) if eval_source == "holdout" else None
    resp = _assemble_kpis_response(
        session,
        mv,
        metrics,
        total_records,
        clusters_count,
        dup_rate,
        clusters_distribution,
        active_truth_col,
        first_src_name,
        first_src_cols,
        label_count,
        eval_source,
        threshold_w,
        has_saved_tw,
        mode,
        holdout_ctx,
        single_src,
    )
    return resp, ho_metrics, ho_errs


@contextlib.contextmanager
def _open_duckdb_with_tables(store: ProjectStore, cfg: Mapping[str, Any]) -> Any:
    con: Any = None
    input_tables: dict[str, str] = {}
    with contextlib.ExitStack() as stack:
        with contextlib.suppress(Exception):
            con = stack.enter_context(contextlib.closing(store.get_duckdb_cursor()))
            input_tables = resolve_input_tables(con, dict(cfg))
        yield con, input_tables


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
    store: ProjectStore, con: Any, mv_ver: str | None, mv_snap: ClusterModelSnapshot | None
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
    con: Any,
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
