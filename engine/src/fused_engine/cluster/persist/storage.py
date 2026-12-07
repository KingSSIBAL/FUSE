"""Cluster Parquet/in-memory persistence and KPI recording."""

from __future__ import annotations

import contextlib
import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _check_con_cancelled, _qualify_uid_sql, _table_exists
from fused_engine.cluster.metrics import HAIRBALL_NODE_LIMIT, GraphMetricsSummary, summarize_cluster_sizes
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import canonical_model_version_id, resolve_model_version, version_variants

if TYPE_CHECKING:
    import duckdb

    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)


def _replace_view_atomic(con: Any, name: str, select_sql: str) -> None:
    clean = su.unquote_identifier(name)
    q_name = su.escape_identifier(clean)
    if (
        con.execute(
            "SELECT 1 FROM duckdb_tables() WHERE schema_name = 'main' AND table_name = ? LIMIT 1", [clean]
        ).fetchone()
        is not None
    ):
        con.execute(f"DROP TABLE IF EXISTS {q_name}")
    con.execute(f"CREATE OR REPLACE VIEW {q_name} AS {select_sql}")


def _store_write_locks(store: Any) -> tuple[Any, Any]:
    return (
        getattr(store, "_sqlite_lock", None) or contextlib.nullcontext(),
        getattr(store, "_lock", None) or contextlib.nullcontext(),
    )


def _stage_parquet_path(con: duckdb.DuckDBPyConnection, store: Any, rel_name: str) -> Path | None:
    if getattr(store, "in_memory", True):
        return None
    temp_dir = Path(getattr(store, "temp_dir", store.project_dir / "temp")).resolve()
    with contextlib.suppress(Exception):
        if (
            (
                row := con.execute(
                    "SELECT sql FROM duckdb_views() WHERE view_name = ? AND schema_name = 'main'",
                    [su.unquote_identifier(rel_name)],
                ).fetchone()
            )
            and row[0]
            and (m := re.search(r"read_parquet\('((?:''|[^'])+)'\)", str(row[0]), re.IGNORECASE))
        ):
            cand = Path(m.group(1).replace("''", "'")).resolve()
            if cand.name.startswith("_fused_clusters_") and cand.parent == temp_dir:
                return cand
    return None


def _cleanup_stale_cluster_variants(
    store: ProjectStore, cur: Any, model_version: str, cache_dir: Path | None, target_pq: Path | None
) -> None:
    target_norm = os.path.normcase(target_pq.resolve()) if target_pq is not None else None
    hydrated = getattr(store, "_hydrated_views", None)
    for variant in version_variants(model_version):
        if variant.lower() != model_version.lower():
            sib_rel = f"clusters_{variant}"
            su.drop_rel(cur, sib_rel)
            if isinstance(hydrated, set):
                hydrated.discard(sib_rel)
        if cache_dir is not None and target_norm is not None:
            sib_pq = cache_dir / f"clusters_{variant}.parquet"
            if os.path.normcase(sib_pq.resolve()) != target_norm:
                with contextlib.suppress(OSError):
                    sib_pq.unlink(missing_ok=True)


def _write_clusters_cache_parquet(
    store: ProjectStore, cur: Any, query_sql: str, model_version: str, target_table: str
) -> None:
    cache_dir = getattr(store, "cache_dir", store.project_dir / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_pq = cache_dir / f"clusters_{model_version}.parquet"
    try:
        store.write_parquet_atomic(query_sql, target_pq, con=cur, mount_view_as=target_table)
    except Exception:
        with contextlib.suppress(Exception):
            store.hydrate_views(con=getattr(cur, "_raw", getattr(cur, "_cursor", cur)))
        raise
    _cleanup_stale_cluster_variants(store, cur, model_version, cache_dir, target_pq)


def _resolve_hairball_cutoff(
    metrics: GraphMetricsSummary | dict[str, Any] | None, hairball_node_cutoff: int | None
) -> int:
    if hairball_node_cutoff is not None:
        return max(1, int(hairball_node_cutoff))
    if isinstance(metrics, Mapping) and metrics.get("hairball_node_cutoff") is not None:
        return max(1, int(metrics["hairball_node_cutoff"]))
    if (gm_cut := getattr(metrics, "hairball_node_cutoff", None)) is not None:
        return max(1, int(gm_cut))
    return HAIRBALL_NODE_LIMIT


def _build_cluster_kpis(sz: dict[str, Any], metrics: GraphMetricsSummary | dict[str, Any] | None) -> dict[str, Any]:
    m_dict = (metrics.to_dict() if hasattr(metrics, "to_dict") else dict(metrics)) if metrics is not None else {}
    kpis: dict[str, Any] = {
        "total_clusters": sz["total_clusters"],
        "singletons": sz["singletons"],
        "multi_record_clusters": sz["multi_record_clusters"],
        "max_cluster_size": sz["max_cluster_size"],
        "size_histogram": sz["size_histogram"],
        "density_summary": m_dict.get("density_summary", {"mean_density": 1.0}),
        "suspicious_clusters": m_dict.get("suspicious_clusters", []),
        "ktruss_hairball_count": int(m_dict.get("ktruss_hairball_count", 0)),
        "min_maxst_confidence": m_dict.get("min_maxst_confidence"),
    }
    if m_dict.get("truth_col"):
        kpis["truth_col"] = m_dict["truth_col"]
    return kpis


def _persist_empty_clusters_table(
    store: ProjectStore, cur: Any, model_version: str, target_table: str
) -> dict[str, Any]:
    q_target = su.escape_identifier(target_table)
    if store.in_memory:
        su.drop_rel(cur, "clusters")
        su.drop_rel(cur, target_table)
        cur.execute(f"CREATE OR REPLACE TABLE {q_target} (cluster_id VARCHAR, unique_id VARCHAR)")
        _cleanup_stale_cluster_variants(store, cur, model_version, None, None)
    else:
        _write_clusters_cache_parquet(
            store,
            cur,
            "SELECT CAST(NULL AS VARCHAR) AS cluster_id, CAST(NULL AS VARCHAR) AS unique_id WHERE FALSE",
            model_version,
            target_table,
        )
    if target_table != "clusters":
        _replace_view_atomic(cur, "clusters", f"SELECT cluster_id, unique_id FROM {q_target}")  # noqa: S608
    return {
        "total_clusters": 0,
        "singletons": 0,
        "multi_record_clusters": 0,
        "max_cluster_size": 0,
        "size_histogram": {},
        "density_summary": {"mean_density": 1.0, "min_density": 1.0, "max_density": 1.0},
        "suspicious_clusters": [],
    }


def _verify_no_cluster_row_drops(cur: Any, clusters_table: str) -> tuple[int, str]:
    q_src = su.escape_identifier(clusters_table)
    src_cols = {c.lower(): c for c in su.describe_cols(cur, clusters_table)}
    uid_col = src_cols.get("unique_id") or src_cols.get("id") or "unique_id"
    q_uid = su.escape_identifier(uid_col)
    if "source_dataset" in src_cols:
        q_sd = su.escape_identifier(src_cols["source_dataset"])
        key_expr = _qualify_uid_sql(q_uid, q_sd, lower_pfx=True)
        sel_cols = f"cluster_id, {_qualify_uid_sql(q_uid, q_sd)} AS unique_id"
        part_expr = key_expr
    else:
        key_expr = f"CAST({q_uid} AS VARCHAR)"
        sel_cols = f"cluster_id, {q_uid} AS unique_id" if uid_col != "unique_id" else "cluster_id, unique_id"
        part_expr = q_uid
    row = cur.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT CASE WHEN {q_uid} IS NOT NULL THEN {key_expr} END) FROM {q_src}"  # noqa: S608
    ).fetchone()
    tot_in, dist_in = (int(row[0] or 0), int(row[1] or 0)) if row else (0, 0)
    if dist_in != tot_in:
        raise ValueError(
            f"Refusing to persist clusters from '{clusters_table}': {tot_in - dist_in} duplicate or NULL unique_id row(s) would be dropped."
        )
    return (
        tot_in,
        f"SELECT {sel_cols} FROM {q_src} QUALIFY ROW_NUMBER() OVER (PARTITION BY {part_expr} ORDER BY cluster_id) = 1",  # noqa: S608
    )


def _persist_inmem_populated_clusters(
    store: ProjectStore, cur: Any, model_version: str, target_table: str, dedup_sql: str, expected_rows: int
) -> dict[str, Any]:
    q_target = su.escape_identifier(target_table)
    stg_table = f"{target_table}__staging"
    q_stg = su.escape_identifier(stg_table)
    cur.execute(f"CREATE OR REPLACE TABLE {q_stg} AS {dedup_sql}")
    try:
        sz = summarize_cluster_sizes(cur, stg_table)
        if int(sz["total_records"]) != expected_rows:
            raise ValueError(
                f"Cluster persistence row mismatch for '{target_table}': expected {expected_rows}, got {sz['total_records']}."
            )
        if target_table != "clusters":
            su.drop_rel(cur, "clusters")
        su.drop_rel(cur, target_table)
        cur.execute(f"ALTER TABLE {q_stg} RENAME TO {q_target}")
        _cleanup_stale_cluster_variants(store, cur, model_version, None, None)
        if target_table != "clusters":
            cur.execute(f'CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM {q_target}')  # noqa: S608
    finally:
        su.drop_rel(cur, stg_table)
    return sz


def _persist_populated_clusters_table(
    store: ProjectStore,
    cur: Any,
    model_version: str,
    target_table: str,
    clusters_table: str,
    metrics: GraphMetricsSummary | dict[str, Any] | None,
) -> dict[str, Any]:
    q_target = su.escape_identifier(target_table)
    tot_in, dedup_sql = _verify_no_cluster_row_drops(cur, clusters_table)
    if store.in_memory:
        return _build_cluster_kpis(
            _persist_inmem_populated_clusters(store, cur, model_version, target_table, dedup_sql, tot_in), metrics
        )
    stage_pq = _stage_parquet_path(cur, store, clusters_table) if clusters_table != target_table else None
    _write_clusters_cache_parquet(store, cur, dedup_sql, model_version, target_table)
    if target_table != "clusters":
        _replace_view_atomic(cur, "clusters", f"SELECT cluster_id, unique_id FROM {q_target}")  # noqa: S608
    if stage_pq is not None:
        with contextlib.suppress(OSError):
            stage_pq.unlink(missing_ok=True)
    sz = summarize_cluster_sizes(cur, target_table)
    if int(sz["total_records"]) != tot_in:
        raise ValueError(
            f"Cluster persistence row mismatch for '{target_table}': expected {tot_in}, got {sz['total_records']}."
        )
    return _build_cluster_kpis(sz, metrics)


def persist_clusters(
    store: ProjectStore,
    model_version: str,
    clusters_table: str = "clusters",
    metrics: GraphMetricsSummary | dict[str, Any] | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
    threshold_weight: float | None = None,
    hairball_node_cutoff: int | None = None,
    method: str | None = None,
) -> None:
    model_version = canonical_model_version_id(model_version)
    eff_cutoff = _resolve_hairball_cutoff(metrics, hairball_node_cutoff)
    sqlite_lock, lock_ctx = _store_write_locks(store)
    with sqlite_lock, lock_ctx:
        should_close, cur = con is None, (store.get_duckdb_cursor() if con is None else con)
        try:
            target_table = f"clusters_{model_version}"
            kpis = (
                _persist_empty_clusters_table(store, cur, model_version, target_table)
                if not _table_exists(cur, clusters_table)
                else _persist_populated_clusters_table(store, cur, model_version, target_table, clusters_table, metrics)
            )
            if method:
                kpis["method"] = method
            _check_con_cancelled(cur)

            @retriable_uow()
            def _save_model_metrics() -> None:
                with store.uow() as session:
                    if (mv := resolve_model_version(session, model_version)) is not None:
                        mv.metrics_json = {
                            **(mv.metrics_json or {}),
                            "cluster_metrics": kpis,
                            "hairball_node_cutoff": eff_cutoff,
                        }
                        if threshold_weight is not None:
                            mv.threshold_weight = float(threshold_weight)
                        session.add(mv)

            _save_model_metrics()
        finally:
            if should_close:
                cur.close()
