"""Diagnostic curves and cached cluster metrics helpers for Dashboard."""

from __future__ import annotations

import contextlib
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq
from fastapi import HTTPException, status

from fused_engine.api.deps import find_scored_source, mount_scored_table, prob
from fused_engine.api.routers.dashboard_holdout import (
    HoldoutEvalContext,
    compute_holdout_evaluation,
    raise_known_truth_error,
    score_clerical_labels_unfloored,
    sqlite_labels_predictions_sql,
    truth_space_from_scored_rows,
)
from fused_engine.api.routers.dashboard_stats import safe_float
from fused_engine.cluster.runner import (
    compute_pairwise_truth_space,
    resolve_truth_table_and_col,
    summarize_cluster_sizes,
)
from fused_engine.errors import FuseProblemError
from fused_engine.schemas import CurvePoint, DashboardCurvesResponse
from fused_engine.schemas.review_outputs import ClusterDensitySummary, ClusterMetricsDetailResponse
from fused_engine.splink_layer.training import compute_splink_truth_space_from_scored
from fused_engine.sqlutil import (
    SAFE_IDENTIFIER_REGEX,
    escape_identifier,
    preferred_uid_from_cfg,
    resolve_active_clusters_table,
    table_exists,
)
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import (
    ModelVersion,
    canonical_model_version_id,
    resolve_model_version,
    version_variants,
)

if TYPE_CHECKING:
    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)
_READ_PARQUET_RE = re.compile(r"read_parquet\(\s*'((?:''|[^'])+)'", re.IGNORECASE)
_VIEW_FROM_RE = re.compile(r'\bFROM\s+(?:"?main"?\.)?"?([A-Za-z_][A-Za-z0-9_]*)"?', re.IGNORECASE)
_REQUIRED_CLUSTER_METRIC_KEYS = (
    "total_clusters",
    "singletons",
    "multi_record_clusters",
    "max_cluster_size",
    "size_histogram",
)


@dataclass(frozen=True, slots=True)
class ClusterModelSnapshot:
    version: str
    threshold_weight: float
    metrics_json: dict[str, Any]


def snapshot_model_for_cluster_cache(mv: ModelVersion | None) -> ClusterModelSnapshot | None:
    if mv is None:
        return None
    return ClusterModelSnapshot(
        version=str(mv.version), threshold_weight=float(mv.threshold_weight), metrics_json=dict(mv.metrics_json or {})
    )


def resolve_version_clusters_table(con: Any, mv_version: str | None) -> str | None:
    if not mv_version:
        return resolve_active_clusters_table(con)
    for ver in version_variants(mv_version):
        cand = f"clusters_{ver}"
        if SAFE_IDENTIFIER_REGEX.match(cand) and table_exists(con, cand):
            return cand
    return None


def _parquet_artifact_sig(pq_path: Path) -> dict[str, Any] | None:
    if not pq_path.is_file():
        return None
    with contextlib.suppress(Exception):
        st = pq_path.stat()
        rows = int(pq.read_metadata(pq_path).num_rows)
        return {
            "kind": "parquet",
            "name": pq_path.name,
            "ino": int(st.st_ino),
            "mtime_ns": int(st.st_mtime_ns),
            "size": int(st.st_size),
            "rows": rows,
        }
    return None


def _table_artifact_sig(con: Any, tbl_name: str) -> dict[str, Any] | None:
    with contextlib.suppress(Exception):
        t_row = con.execute(
            "SELECT table_oid FROM duckdb_tables() WHERE table_name = ? AND schema_name = 'main'", [tbl_name]
        ).fetchone()
        if t_row is None:
            return None
        c_row = con.execute(f"SELECT COUNT(*) FROM {escape_identifier(tbl_name)}").fetchone()  # noqa: S608
        return {
            "kind": "table",
            "name": tbl_name,
            "oid": int(t_row[0]),
            "rows": int(c_row[0]) if c_row and c_row[0] else 0,
        }
    return None


def _cluster_artifact_signature(con: Any, tbl_name: str) -> dict[str, Any] | None:
    cur, visited = tbl_name, set[str]()
    for _ in range(4):
        if cur in visited:
            return None
        visited.add(cur)
        v_row = con.execute(
            "SELECT sql FROM duckdb_views() WHERE view_name = ? AND schema_name = 'main'", [cur]
        ).fetchone()
        if v_row is None or not v_row[0]:
            return _table_artifact_sig(con, cur)
        sql = str(v_row[0])
        if m_pq := _READ_PARQUET_RE.search(sql):
            return _parquet_artifact_sig(Path(m_pq.group(1).replace("''", "'")))
        m_from = _VIEW_FROM_RE.search(sql)
        if m_from is None or m_from.group(1).lower() == "read_parquet":
            return None
        cur = m_from.group(1)
    return None


def _cluster_cache_key(con: Any, tbl_name: str, mv_snap: ClusterModelSnapshot | None) -> dict[str, Any] | None:
    if mv_snap is None or (art := _cluster_artifact_signature(con, tbl_name)) is None:
        return None
    return {
        "version": canonical_model_version_id(mv_snap.version),
        "threshold_weight": mv_snap.threshold_weight,
        "artifact": art,
    }


def _is_valid_cached_cluster_metrics(cm: Mapping[str, Any], cache_key: Mapping[str, Any] | None) -> bool:
    if cache_key is None or cm.get("_cache") != cache_key:
        return False
    return all(k in cm for k in _REQUIRED_CLUSTER_METRIC_KEYS) and isinstance(cm.get("size_histogram"), Mapping)


def _read_valid_cached_cluster_metrics(
    con: Any, tbl_name: str, mv_snap: ClusterModelSnapshot | None
) -> dict[str, Any] | None:
    if mv_snap is None:
        return None
    raw_cm = mv_snap.metrics_json.get("cluster_metrics")
    if not isinstance(raw_cm, Mapping):
        return None
    cache_key = _cluster_cache_key(con, tbl_name, mv_snap)
    return dict(raw_cm) if _is_valid_cached_cluster_metrics(raw_cm, cache_key) else None


def _filter_live_suspicious(con: Any, tbl_name: str, suspicious: list[Any]) -> list[dict[str, Any]]:
    cids = [str(sc["cluster_id"]) for sc in suspicious if isinstance(sc, Mapping) and sc.get("cluster_id") is not None]
    if not cids:
        return []
    rows = con.execute(
        f"SELECT CAST(cluster_id AS VARCHAR), COUNT(*)::BIGINT FROM {escape_identifier(tbl_name)} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) GROUP BY cluster_id HAVING COUNT(*) >= 2",  # noqa: S608
        [cids],
    ).fetchall()
    live_sizes = {str(r[0]): int(r[1]) for r in rows}
    out: list[dict[str, Any]] = []
    for sc in suspicious:
        if (
            isinstance(sc, Mapping)
            and (cid := sc.get("cluster_id")) is not None
            and (sz := live_sizes.get(str(cid))) is not None
        ):
            out.append({**sc, "size": sz})
    return out


@retriable_uow()
def _persist_cluster_metrics_cache(store: ProjectStore, mv_version: str, updated_cm: dict[str, Any]) -> None:
    with store.uow() as session:
        if (mv_row := resolve_model_version(session, mv_version)) is not None:
            mv_row.metrics_json = {**(mv_row.metrics_json or {}), "cluster_metrics": updated_cm}
            session.add(mv_row)


def resolve_cached_cluster_metrics(
    store: ProjectStore, con: Any, tbl_name: str, mv_snap: ClusterModelSnapshot | None
) -> dict[str, Any]:
    raw_cm = mv_snap.metrics_json.get("cluster_metrics") if mv_snap is not None else None
    cm = dict(raw_cm) if isinstance(raw_cm, Mapping) else {}
    cache_key = _cluster_cache_key(con, tbl_name, mv_snap)
    if _is_valid_cached_cluster_metrics(cm, cache_key):
        return cm
    s = summarize_cluster_sizes(con, tbl_name)
    live_susp = _filter_live_suspicious(con, tbl_name, list(cm.get("suspicious_clusters", [])))
    updated: dict[str, Any] = {
        **cm,
        "total_clusters": int(s["total_clusters"]),
        "singletons": int(s["singletons"]),
        "multi_record_clusters": int(s["multi_record_clusters"]),
        "max_cluster_size": int(s["max_cluster_size"]),
        "size_histogram": dict(s["size_histogram"]),
        "suspicious_clusters": live_susp,
    }
    if mv_snap is not None and cache_key is not None:
        updated["_cache"] = cache_key
        with contextlib.suppress(Exception):
            _persist_cluster_metrics_cache(store, mv_snap.version, updated)
    else:
        updated.pop("_cache", None)
    return updated


def _parse_density_summary(cm: Mapping[str, Any]) -> ClusterDensitySummary:
    raw = cm.get("density_summary")
    if isinstance(raw, Mapping):
        return ClusterDensitySummary(
            mean_density=safe_float(raw.get("mean_density", 1.0), default=1.0),
            min_density=safe_float(raw.get("min_density", 1.0), default=1.0),
            max_density=safe_float(raw.get("max_density", 1.0), default=1.0),
        )
    return ClusterDensitySummary()


def build_cluster_metrics_response(cm: Mapping[str, Any]) -> ClusterMetricsDetailResponse:
    raw_min_conf = cm.get("min_maxst_confidence")
    min_conf = safe_float(raw_min_conf, default=0.0) if raw_min_conf is not None else None
    return ClusterMetricsDetailResponse(
        total_clusters=int(cm.get("total_clusters", 0)),
        singletons=int(cm.get("singletons", 0)),
        multi_record_clusters=int(cm.get("multi_record_clusters", 0)),
        max_cluster_size=int(cm.get("max_cluster_size", 0)),
        size_histogram=dict(cm.get("size_histogram", {})),
        suspicious_clusters=list(cm.get("suspicious_clusters", [])),
        ktruss_hairball_count=int(cm.get("ktruss_hairball_count", 0)),
        min_maxst_confidence=min_conf,
        density_summary=_parse_density_summary(cm),
    )


def _kpis_from_cluster_summary(cm: Mapping[str, Any]) -> tuple[int, int, dict[str, int]]:
    hist = {str(k): int(v) for k, v in (cm.get("size_histogram") or {}).items()}
    total_records = sum(int(k) * v for k, v in hist.items() if k.isdigit())
    return total_records, int(cm.get("total_clusters", 0)), dict(list(hist.items())[:10])


def collect_cluster_kpis(
    con: Any,
    input_tables: Mapping[str, str],
    mv_version: str | None = None,
    mv_snap: ClusterModelSnapshot | None = None,
    *,
    precomputed_cm: Mapping[str, Any] | None = None,
) -> tuple[int, int, float, dict[str, int]]:
    total_records, clusters_count, dup_rate, dist = 0, 0, 0.0, dict[str, int]()
    if precomputed_cm is not None and "size_histogram" in precomputed_cm and "total_clusters" in precomputed_cm:
        total_records, clusters_count, dist = _kpis_from_cluster_summary(precomputed_cm)
    elif clusters_tbl := resolve_version_clusters_table(con, mv_version):
        if (cached := _read_valid_cached_cluster_metrics(con, clusters_tbl, mv_snap)) is not None:
            total_records, clusters_count, dist = _kpis_from_cluster_summary(cached)
        else:
            sz = summarize_cluster_sizes(con, clusters_tbl)
            hist = dict(sz["size_histogram"])
            total_records, clusters_count = int(sz["total_records"]), int(sz["total_clusters"])
            dist = dict(list(hist.items())[:10])
    if total_records > 0:
        dup_rate = max(0.0, float(total_records - clusters_count) / float(total_records))
    if total_records == 0:
        for tbl in input_tables.values():
            with contextlib.suppress(Exception):
                r_cnt = con.execute(f"SELECT count(*) FROM {escape_identifier(tbl)}").fetchone()  # noqa: S608
                total_records += int(r_cnt[0]) if r_cnt and r_cnt[0] is not None else 0
    return total_records, clusters_count, dup_rate, dist


def curves_from_truth_space_records(recs: Sequence[Mapping[str, Any]]) -> DashboardCurvesResponse:
    pr_pts: list[CurvePoint] = []
    roc_pts: list[CurvePoint] = []
    thr_pts: list[CurvePoint] = []
    for r in recs:
        raw_th = r.get("truth_threshold")
        if raw_th is None or not math.isfinite(th := float(raw_th)):
            continue
        pr_pts.append(CurvePoint(x=safe_float(r.get("recall")), y=safe_float(r.get("precision")), threshold=th))
        roc_pts.append(CurvePoint(x=safe_float(r.get("fp_rate")), y=safe_float(r.get("tp_rate")), threshold=th))
        thr_pts.append(CurvePoint(x=th, y=safe_float(r.get("f1")), threshold=th))
    return DashboardCurvesResponse(precision_recall=pr_pts, roc=roc_pts, threshold_selection=thr_pts)


def _run_holdout_eval_or_422(
    con: Any,
    store: ProjectStore,
    mv: ModelVersion | None,
    cfg: Mapping[str, Any],
    holdout_ctx: HoldoutEvalContext,
    threshold_w: float,
) -> list[dict[str, Any]]:
    try:
        recs, _, _, _ = compute_holdout_evaluation(con, store, mv, cfg, holdout_ctx, threshold_w=threshold_w)
        return recs
    except ValueError as e:
        raise_known_truth_error(e)
        raise


def holdout_curves(
    store: ProjectStore, mv: ModelVersion | None, holdout_ctx: HoldoutEvalContext | None, mode: str
) -> DashboardCurvesResponse | None:
    if holdout_ctx is None or not holdout_ctx.rows:
        return DashboardCurvesResponse() if mode == "holdout" else None
    mv_ver = mv.version if mv is not None else None
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        cfg = store.read_config()
        if (
            mode != "holdout"
            and resolve_truth_table_and_col(con, store, cfg=cfg) is not None
            and find_scored_source(store, mv_ver, fallback_any=(mv_ver is None)) is not None
        ):
            return None
        tw = float(mv.threshold_weight) if mv and mv.threshold_weight is not None else 0.0
        recs = _run_holdout_eval_or_422(con, store, mv, cfg, holdout_ctx, tw)
        return curves_from_truth_space_records(recs)


def truth_curves_fallback(store: ProjectStore, mv_version: str | None) -> DashboardCurvesResponse | None:
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            cfg = store.read_config()
            if (truth_info := resolve_truth_table_and_col(con, store, cfg=cfg)) is None:
                return None
            with mount_scored_table(con, store, mv_version) as (scored_tbl, _):
                if not scored_tbl:
                    return None
                recs = compute_pairwise_truth_space(
                    con=con, scored_table=scored_tbl, truth_table=truth_info[0], truth_col=truth_info[2], cfg=cfg
                )
                return curves_from_truth_space_records(recs)
    except (FuseProblemError, HTTPException):
        raise
    except ValueError as e:
        if "TRUTH_CLUSTER_EXPLOSION" in str(e):
            raise prob(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "TRUTH_CLUSTER_EXPLOSION",
                str(e),
                "Sanitize placeholder values or choose a higher-cardinality ground-truth entity column.",
            ) from e
        logger.debug("Failed computing ground-truth curves: %s", e)
    except Exception as e:
        logger.debug("Failed computing ground-truth curves: %s", e)
    return None


def _nonempty_curves(recs: Sequence[Mapping[str, Any]]) -> DashboardCurvesResponse | None:
    curves = curves_from_truth_space_records(recs)
    return curves if (curves.precision_recall or curves.roc or curves.threshold_selection) else None


def _curves_from_clerical_sql(
    con: Any, session: Any, scored_src: str, label_set_id: str | None, cfg: Mapping[str, Any]
) -> DashboardCurvesResponse | None:
    with sqlite_labels_predictions_sql(
        con, session, scored_src, label_set_id=label_set_id, preferred_uid=preferred_uid_from_cfg(cfg)
    ) as sql:
        if not sql or con.execute(f"SELECT 1 FROM ({sql}) WHERE found_by_blocking_rules LIMIT 1").fetchone() is None:  # noqa: S608
            return None
        return _nonempty_curves(compute_splink_truth_space_from_scored(con, sql, total_labels=None))


def training_label_curves(
    store: ProjectStore, session: Any, mv: ModelVersion | None, mv_version: str | None, label_set_id: str | None
) -> DashboardCurvesResponse | None:
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            cfg = store.read_config()
            if (unfl := score_clerical_labels_unfloored(con, store, session, mv, cfg, label_set_id)) is not None:
                if not any(bool(r.get("found_by_blocking_rules")) for r in unfl):
                    return None
                return _nonempty_curves(truth_space_from_scored_rows(con, unfl))
            scored_src = find_scored_source(
                store, mv_version, fallback_any=mv_version is None, include_pool=False
            ) or find_scored_source(store, mv_version, fallback_any=mv_version is None, include_pool=True)
            return _curves_from_clerical_sql(con, session, scored_src, label_set_id, cfg) if scored_src else None
    except Exception as e:
        logger.debug("Failed computing clerical label curves: %s", e)
        return None
