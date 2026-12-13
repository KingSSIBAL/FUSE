"""Atomic Parquet + SQLite persistence coordinator and rollback backup state (F-026)."""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import (
    _detect_multisource,
    _effective_source_canon_map,
    _should_mount_active_clusters,
    _table_exists,
)
from fused_engine.cluster.incremental_subgraph import (
    _resolve_hairball_cutoff,
    _summarize_topology_entries,
    compute_incremental_cluster_topology,
)
from fused_engine.storage.models import (
    BridgeResolution,
    ClusterTombstone,
    Job,
    canonical_model_version_id,
    resolve_model_version,
    version_variants,
)
from fused_engine.storage.parquet_backup import ParquetBackupStage

from .edges import _mount_version_scored_views, _persist_incremental_scored_edges
from .staging import (
    _drop_cluster_staging_rels,
    _drop_inc_tf_tables,
    _persist_bridge_resolutions,
    _replace_view_atomic,
    _stage_incremental_overlay,
    rollback_incremental_staging,
)
from .telemetry import (
    _collect_overlay_touched_cids,
    _compute_drift_telemetry,
    _compute_overlay_tombstones,
    _count_relation_rows,
    _load_prev_cluster_metrics,
    _merge_incremental_cluster_metrics,
    _persist_tombstones_and_drift_atomic,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    import duckdb

    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)


@dataclass
class _PersistBackupState:
    parquet_stage: ParquetBackupStage = field(default_factory=ParquetBackupStage)
    scored_dir: Path | None = None
    inmem_cl_snap: str | None = None
    created_bridge_ids: list[str] = field(default_factory=list)
    created_tombstone_ids: list[int] = field(default_factory=list)
    created_job_id: str | None = None
    drift_model_version: str | None = None
    prev_drift_telemetry: dict[str, Any] | None = None
    drift_telemetry_persisted: bool = False
    prev_cluster_metrics: dict[str, Any] | None = None
    cluster_metrics_persisted: bool = False
    created_drift_ref_table: str | None = None

    @property
    def tok(self) -> str:
        return self.parquet_stage.tok

    @property
    def parquet_backups(self) -> list[tuple[Path, Path | None]]:
        return self.parquet_stage.entries

    def stage_parquet(self, target_pq: Path) -> None:
        self.parquet_stage.stage(target_pq)


def _resolve_target_clusters_parquet(store: ProjectStore, clusters_table: str, model_version: str) -> Path:
    cache_dir = getattr(store, "cache_dir", store.project_dir / "cache")
    ver = canonical_model_version_id(model_version)
    existing_pq = next((p for v in version_variants(ver) if (p := cache_dir / f"clusters_{v}.parquet").is_file()), None)
    if clusters_table.startswith("clusters_"):
        cand_pq = cache_dir / f"{clusters_table}.parquet"
        return cand_pq if cand_pq.is_file() or existing_pq is None else existing_pq
    return existing_pq or (cache_dir / f"clusters_{ver}.parquet")


def _persist_incremental_cluster_assignments(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    new_clusters_assigned: list[dict[str, Any]],
    clusters_table: str,
    model_version: str,
    *,
    is_ms: bool = False,
    source_canon_map: Mapping[str, str] | None = None,
    backup: _PersistBackupState | None = None,
    touched_cids_out: set[str] | None = None,
) -> list[tuple[str, str | None, str]]:
    update_active = _should_mount_active_clusters(store, clusters_table, model_version)
    tombstones: list[tuple[str, str | None, str]] = []
    try:
        merge_sql = _stage_incremental_overlay(
            con,
            new_clusters_assigned,
            clusters_table,
            is_ms=is_ms,
            source_canon_map=source_canon_map,
            update_active=update_active,
        )
        if touched_cids_out is not None:
            touched_cids_out.update(_collect_overlay_touched_cids(con, is_ms=is_ms, source_canon_map=source_canon_map))
        tombstones = _compute_overlay_tombstones(con, is_ms=is_ms, source_canon_map=source_canon_map)
        target_pq = _resolve_target_clusters_parquet(store, clusters_table, model_version)
        if backup is not None and not getattr(store, "in_memory", True):
            backup.stage_parquet(target_pq)
        mount_target = "clusters" if update_active else clusters_table
        store.write_parquet_atomic(merge_sql, target_pq, con=con, mount_view_as=mount_target)
        if update_active and clusters_table != "clusters":
            _replace_view_atomic(con, clusters_table, 'SELECT cluster_id, unique_id FROM "clusters"')
        if target_pq.stem not in ("clusters", clusters_table) and _table_exists(con, target_pq.stem):
            _replace_view_atomic(
                con,
                target_pq.stem,
                f"SELECT cluster_id, unique_id FROM {su.escape_identifier(mount_target)}",  # noqa: S608
            )
        return tombstones
    except Exception as exc:
        with contextlib.suppress(Exception):
            rollback_incremental_staging(con, store, clusters_table=clusters_table)
        logger.error("Failed updating %s table with incremental assignments: %s", clusters_table, exc)
        raise
    finally:
        _drop_cluster_staging_rels(con)


def _snapshot_inmem_clusters_before_persist(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    clusters_table: str,
    model_version: str,
    backup: _PersistBackupState,
) -> None:
    if (
        not getattr(store, "in_memory", True)
        and _resolve_target_clusters_parquet(store, clusters_table, model_version).is_file()
    ):
        return
    src = (
        "_fused_inc_base"
        if _table_exists(con, "_fused_inc_base")
        else (clusters_table if _table_exists(con, clusters_table) else None)
    )
    if src is not None:
        snap = f"_fused_inc_cl_snap_{backup.tok}"
        con.execute(f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(snap)} AS {su.project_select_sql(con, src)}")
        backup.inmem_cl_snap = snap


def _restore_parquet_backups(backup: _PersistBackupState) -> bool:
    return any(target_pq.name.startswith("clusters_") for target_pq in backup.parquet_stage.restore())


def _restore_drift_telemetry_in_session(sess: Any, backup: _PersistBackupState) -> None:
    if (
        not backup.drift_telemetry_persisted and not backup.cluster_metrics_persisted
    ) or not backup.drift_model_version:
        return
    mv = resolve_model_version(sess, backup.drift_model_version)
    if mv is None:
        return
    mj = dict(mv.metrics_json or {})
    if backup.drift_telemetry_persisted:
        if backup.prev_drift_telemetry is not None:
            mj["drift_telemetry"] = backup.prev_drift_telemetry
        else:
            mj.pop("drift_telemetry", None)
    if backup.cluster_metrics_persisted:
        if backup.prev_cluster_metrics is not None:
            mj["cluster_metrics"] = backup.prev_cluster_metrics
        else:
            mj.pop("cluster_metrics", None)
    mv.metrics_json = mj
    sess.add(mv)


def _rollback_sqlite_bridges(store: ProjectStore, backup: _PersistBackupState) -> None:
    if (
        not backup.created_bridge_ids
        and not backup.created_tombstone_ids
        and not backup.drift_telemetry_persisted
        and not backup.cluster_metrics_persisted
    ) or not hasattr(store, "uow"):
        return
    with contextlib.suppress(Exception), store.uow() as sess:
        if backup.created_bridge_ids:
            sess.execute(delete(BridgeResolution).where(BridgeResolution.id.in_(backup.created_bridge_ids)))
        if backup.created_tombstone_ids:
            sess.execute(delete(ClusterTombstone).where(ClusterTombstone.id.in_(backup.created_tombstone_ids)))
        if backup.created_job_id is not None:
            sess.execute(delete(Job).where(Job.id == backup.created_job_id))
        _restore_drift_telemetry_in_session(sess, backup)


def _rollback_persist_backup_state(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    clusters_table: str,
    *,
    update_active: bool,
    backup: _PersistBackupState,
) -> None:
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    _rollback_sqlite_bridges(store, backup)
    if backup.created_drift_ref_table:
        with contextlib.suppress(Exception):
            su.drop_rel(raw_con, backup.created_drift_ref_table)
    had_disk_clusters = _restore_parquet_backups(backup)
    if backup.scored_dir is not None:
        with contextlib.suppress(Exception):
            _mount_version_scored_views(raw_con, store, backup.scored_dir, update_active=update_active)
    if had_disk_clusters and not getattr(store, "in_memory", True) and hasattr(store, "hydrate_views"):
        with contextlib.suppress(Exception):
            store.hydrate_views(con=raw_con)
    elif backup.inmem_cl_snap and su.table_exists(raw_con, backup.inmem_cl_snap):
        with contextlib.suppress(Exception):
            su.drop_rel(raw_con, clusters_table)
            raw_con.execute(
                f"CREATE OR REPLACE TABLE {su.escape_identifier(clusters_table)} AS {su.project_select_sql(raw_con, backup.inmem_cl_snap)}"
            )
            if clusters_table != "clusters" and update_active:
                _replace_view_atomic(raw_con, "clusters", su.project_select_sql(raw_con, clusters_table))


def _cleanup_persist_backup_state(con: duckdb.DuckDBPyConnection, backup: _PersistBackupState) -> None:
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    backup.parquet_stage.cleanup()
    if backup.inmem_cl_snap:
        su.drop_rel(raw_con, backup.inmem_cl_snap)
    su.drop_rel(raw_con, "_fused_inc_bridge_uids")
    su.drop_rel(raw_con, "_fused_inc_new_cids")
    _drop_inc_tf_tables(raw_con)


def _needs_persist_rollback(backup: _PersistBackupState) -> bool:
    return bool(
        backup.parquet_stage.has_staged
        or backup.created_bridge_ids
        or backup.created_tombstone_ids
        or backup.drift_telemetry_persisted
        or backup.cluster_metrics_persisted
        or backup.created_drift_ref_table
        or backup.inmem_cl_snap
    )


def _compute_persist_topology_update(
    con: duckdb.DuckDBPyConnection,
    clusters_table: str,
    touched_cids: set[str],
    *,
    existing_edges_table: str,
    cfg: Mapping[str, Any] | None,
    source_canon_map: Mapping[str, str],
    is_ms: bool,
    threshold_weight: float,
    seed: int,
    prev_cm: dict[str, Any] | None,
    mv_hb: int | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    if not touched_cids:
        return {}, None
    hb_limit = _resolve_hairball_cutoff(cfg, None, mv_hb)
    topo_by_cid = compute_incremental_cluster_topology(
        con,
        clusters_table,
        touched_cids,
        existing_edges_table=existing_edges_table,
        is_ms=is_ms,
        source_canon_map=source_canon_map,
        threshold_weight=threshold_weight,
        hairball_node_cutoff=hb_limit,
        seed=seed,
        cfg=cfg,
    )
    updated_cm = _merge_incremental_cluster_metrics(
        con, clusters_table, prev_cm or {}, topo_by_cid, touched_cids, hb_limit=hb_limit
    )
    return topo_by_cid, updated_cm


def _record_persist_tombstones_and_telemetry(
    store: ProjectStore,
    tombstones: Sequence[tuple[str, str | None, str]],
    drift_telemetry: dict[str, Any] | None,
    prev_drift_telemetry: dict[str, Any] | None,
    backup: _PersistBackupState,
    *,
    job_id: str | None,
    model_version: str,
    telemetry_out: dict[str, Any] | None,
    cluster_topology: Mapping[str, Mapping[str, Any]] | None = None,
    cluster_metrics: dict[str, Any] | None = None,
    prev_cluster_metrics: dict[str, Any] | None = None,
) -> None:
    backup.drift_model_version = model_version
    backup.prev_drift_telemetry = prev_drift_telemetry
    backup.prev_cluster_metrics = prev_cluster_metrics
    backup.created_tombstone_ids, backup.drift_telemetry_persisted, backup.cluster_metrics_persisted = (
        _persist_tombstones_and_drift_atomic(
            store,
            tombstones,
            drift_telemetry,
            batch_id=job_id or f"inc_{backup.tok}",
            model_version=model_version,
            cluster_metrics=cluster_metrics,
        )
    )
    if telemetry_out is not None:
        telemetry_out["tombstones"] = [
            {"old_cluster_id": o, "new_cluster_id": n, "event_type": e} for o, n, e in tombstones
        ]
        if drift_telemetry is not None:
            telemetry_out["drift_telemetry"] = drift_telemetry
        topo_map = dict(cluster_topology or {})
        ktruss_cnt, min_conf = _summarize_topology_entries(topo_map)
        telemetry_out["cluster_topology"] = topo_map
        telemetry_out["ktruss_hairball_count"] = ktruss_cnt
        telemetry_out["min_maxst_confidence"] = min_conf


def _count_two_source_sizes(con: duckdb.DuckDBPyConnection, table_name: str) -> tuple[int, int] | None:
    if not _table_exists(con, table_name):
        return None
    cols = {c.lower() for c in su.describe_cols(con, table_name)}
    q_tbl = su.escape_identifier(table_name)
    if "source_dataset" in cols:
        rows = con.execute(
            f"SELECT LOWER(TRIM(CAST(source_dataset AS VARCHAR))) AS s, COUNT(*) FROM {q_tbl} "  # noqa: S608
            "WHERE source_dataset IS NOT NULL AND TRIM(CAST(source_dataset AS VARCHAR)) != '' GROUP BY 1 ORDER BY 1"
        ).fetchall()
    elif "unique_id" in cols:
        rows = con.execute(
            f"SELECT LOWER(TRIM(split_part(CAST(unique_id AS VARCHAR), ':', 1))) AS s, COUNT(*) FROM {q_tbl} "  # noqa: S608
            "WHERE strpos(CAST(unique_id AS VARCHAR), ':') > 0 GROUP BY 1 ORDER BY 1"
        ).fetchall()
    else:
        return None
    if len(rows) != 2:
        return None
    return int(rows[0][1]), int(rows[1][1])


def persist_incremental_results(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    assignments: list[dict[str, Any]],
    bridges: list[dict[str, Any]],
    *,
    clusters_table: str = "clusters",
    model_version: str = "v0001",
    total_records: int = 0,
    job_id: str | None = None,
    existing_edges_table: str = "scored_pairs",
    on_commit: Callable[[], None] | None = None,
    force_clusters_persist: bool = False,
    telemetry_out: dict[str, Any] | None = None,
    seed: int | None = None,
    min_match_weight: float | None = None,
    threshold_weight: float | None = None,
) -> None:
    from fused_engine.cluster import incremental as _inc_mod

    persist_br_fn = getattr(_inc_mod, "_persist_bridge_resolutions", _persist_bridge_resolutions)
    model_version = canonical_model_version_id(model_version)
    sqlite_lock = getattr(store, "_sqlite_lock", None) or contextlib.nullcontext()
    lock_ctx = getattr(store, "_lock", None) or contextlib.nullcontext()
    with sqlite_lock, lock_ctx:
        cfg = store.read_config() if hasattr(store, "read_config") else None
        is_ms = _detect_multisource(con, store, clusters_table, existing_edges_table)
        update_active = _should_mount_active_clusters(store, clusters_table, model_version)
        source_canon_map = _effective_source_canon_map(con, store, cfg)
        has_edge_changes = _table_exists(con, "_fused_inc_edges_overlay") or _table_exists(
            con, "_fused_inc_rescored_uids"
        )
        should_persist_cl = force_clusters_persist or bool(assignments) or _table_exists(con, "_fused_inc_overlay")
        base_rel = "_fused_inc_base" if _table_exists(con, "_fused_inc_base") else clusters_table
        n_base_records = _count_relation_rows(con, base_rel)
        is_lo_cfg = is_ms and su.normalize_link_mode((cfg or {}).get("link_mode"), default="") in ("link", "link_only")
        base_pair_sz = _count_two_source_sizes(con, base_rel) if is_lo_cfg else None
        backup = _PersistBackupState()
        if should_persist_cl:
            _snapshot_inmem_clusters_before_persist(con, store, clusters_table, model_version, backup)
        try:
            tombstones: list[tuple[str, str | None, str]] = []
            touched_cids: set[str] = set()
            if should_persist_cl:
                tombstones = _persist_incremental_cluster_assignments(
                    con,
                    store,
                    assignments,
                    clusters_table,
                    model_version,
                    is_ms=is_ms,
                    source_canon_map=source_canon_map,
                    backup=backup,
                    touched_cids_out=touched_cids,
                )
            n_curr_records = (
                _count_relation_rows(con, clusters_table) if _table_exists(con, clusters_table) else n_base_records
            )
            curr_pair_sz = (
                _count_two_source_sizes(con, clusters_table)
                if (is_lo_cfg and _table_exists(con, clusters_table))
                else base_pair_sz
            )
            eff_seed = su.resolve_project_seed(cfg, seed)
            prev_cm, mv_hb, mv_thr = _load_prev_cluster_metrics(store, model_version)
            eff_threshold = (
                float(threshold_weight) if threshold_weight is not None else (mv_thr if mv_thr is not None else 0.0)
            )
            topo_by_cid, updated_cm = _compute_persist_topology_update(
                con,
                clusters_table,
                touched_cids,
                existing_edges_table=existing_edges_table,
                cfg=cfg,
                source_canon_map=source_canon_map,
                is_ms=is_ms,
                threshold_weight=eff_threshold,
                seed=eff_seed,
                prev_cm=prev_cm,
                mv_hb=mv_hb,
            )
            eff_nb, eff_nbo = (base_pair_sz[0], base_pair_sz[1]) if base_pair_sz else (n_base_records, None)
            eff_nc, eff_nco = (curr_pair_sz[0], curr_pair_sz[1]) if curr_pair_sz else (n_curr_records, None)
            drift_telemetry, prev_drift = (
                _compute_drift_telemetry(
                    con,
                    store,
                    existing_edges_table,
                    model_version,
                    n_base_records=eff_nb,
                    n_curr_records=eff_nc,
                    seed=eff_seed,
                    backup=backup,
                    min_match_weight=min_match_weight,
                    threshold_weight=eff_threshold,
                    link_only=bool(is_lo_cfg and base_pair_sz and curr_pair_sz),
                    n_base_other=eff_nbo,
                    n_curr_other=eff_nco,
                )
                if has_edge_changes
                else (None, None)
            )
            if has_edge_changes:
                _persist_incremental_scored_edges(
                    con,
                    store,
                    existing_edges_table,
                    model_version,
                    cfg,
                    source_canon_map,
                    is_ms=is_ms,
                    update_active=update_active,
                    backup=backup,
                )
            if bridges:
                backup.created_bridge_ids, backup.created_job_id = persist_br_fn(
                    store, bridges, total_records or len(assignments), job_id=job_id, model_version=model_version
                )
            _record_persist_tombstones_and_telemetry(
                store,
                tombstones,
                drift_telemetry,
                prev_drift,
                backup,
                job_id=job_id,
                model_version=model_version,
                telemetry_out=telemetry_out,
                cluster_topology=topo_by_cid,
                cluster_metrics=updated_cm,
                prev_cluster_metrics=prev_cm,
            )
            if on_commit is not None:
                on_commit()
        except Exception:
            if _needs_persist_rollback(backup):
                _rollback_persist_backup_state(con, store, clusters_table, update_active=update_active, backup=backup)
            raise
        finally:
            _cleanup_persist_backup_state(con, backup)
