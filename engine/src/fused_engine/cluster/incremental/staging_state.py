"""In-job bridge UID staging, new CID tracking, and unpersisted incremental overlay views."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sqlalchemy import select

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import (
    _lower_pfx,
    _qualify_uid,
    _register_arrow_temp_table,
    _should_mount_active_clusters,
    _table_exists,
)
from fused_engine.cluster.incremental_persist import _stage_incremental_overlay
from fused_engine.storage.models import BridgeResolution, Job, canonical_model_version_id

if TYPE_CHECKING:
    import duckdb

    from fused_engine.storage.store import ProjectStore


def _sqlite_bridge_matches_version(jparams: Any, canon_mv: str, *, is_active: bool) -> bool:
    if isinstance(jparams, Mapping) and (raw_mv := str(jparams.get("model_version") or "").strip()):
        return canonical_model_version_id(raw_mv) == canon_mv
    return is_active


def _load_pending_bridge_uids(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore | None,
    clusters_table: str,
    model_version: str,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
) -> set[str]:
    out: set[str] = set()
    use_cmp = is_ms or bool(src_canon_map)
    if _table_exists(con, "_fused_inc_bridge_uids"):
        for (u_val,) in con.execute("SELECT uid FROM _fused_inc_bridge_uids").fetchall():
            u_s = str(u_val)
            out.add(u_s)
            if use_cmp:
                out.add(_lower_pfx(u_s, is_ms=is_ms, source_canon_map=src_canon_map))
    if store is not None and hasattr(store, "get_sqlite_session"):
        canon_mv = canonical_model_version_id(model_version)
        is_active = _should_mount_active_clusters(store, clusters_table, model_version)
        with contextlib.suppress(Exception), store.get_sqlite_session() as sess:
            rows = sess.execute(
                select(BridgeResolution.uid, BridgeResolution.src, Job.params_json)
                .outerjoin(Job, BridgeResolution.incremental_job_id == Job.id)
                .where(BridgeResolution.status == "pending")
            ).all()
            for b_uid, b_src, jparams in rows:
                if _sqlite_bridge_matches_version(jparams, canon_mv, is_active=is_active):
                    q_u = _qualify_uid(str(b_uid), b_src, is_ms, src_canon_map)
                    out.add(q_u)
                    if use_cmp:
                        out.add(_lower_pfx(q_u, is_ms=is_ms, source_canon_map=src_canon_map))
    return out


def _stage_pending_bridge_uids(
    con: duckdb.DuckDBPyConnection,
    bridges: Sequence[Mapping[str, Any]],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
) -> None:
    if not bridges:
        return
    con.execute("CREATE TABLE IF NOT EXISTS _fused_inc_bridge_uids (uid VARCHAR)")
    uids = list(
        dict.fromkeys(
            _qualify_uid(str(b["uid"]), b.get("src"), is_ms, src_canon_map) for b in bridges if b.get("uid") is not None
        )
    )
    if not uids:
        return
    _register_arrow_temp_table(con, "_fused_inc_bridge_batch", {"uid": uids}, pa.schema([("uid", pa.string())]))
    try:
        con.execute(
            "INSERT INTO _fused_inc_bridge_uids SELECT b.uid FROM _fused_inc_bridge_batch b WHERE NOT EXISTS (SELECT 1 FROM _fused_inc_bridge_uids e WHERE e.uid = b.uid)"
        )
    finally:
        su.drop_rel(con, "_fused_inc_bridge_batch")


def _load_in_job_new_cids(con: duckdb.DuckDBPyConnection) -> set[str]:
    if not _table_exists(con, "_fused_inc_new_cids"):
        return set()
    return {str(r[0]) for r in con.execute("SELECT cluster_id FROM _fused_inc_new_cids").fetchall() if r[0] is not None}


def _stage_in_job_new_cids(con: duckdb.DuckDBPyConnection, assigned: Sequence[Mapping[str, Any]]) -> None:
    cids = list(
        dict.fromkeys(
            str(a["cluster_id"])
            for a in assigned
            if a.get("status") in ("singleton", "joined") and a.get("cluster_id") is not None
        )
    )
    if not cids:
        return
    con.execute("CREATE TABLE IF NOT EXISTS _fused_inc_new_cids (cluster_id VARCHAR)")
    _register_arrow_temp_table(
        con, "_fused_inc_new_cids_batch", {"cluster_id": cids}, pa.schema([("cluster_id", pa.string())])
    )
    try:
        anti_base = (
            " AND NOT EXISTS (SELECT 1 FROM _fused_inc_base b WHERE CAST(b.cluster_id AS VARCHAR) = nb.cluster_id)"
            if _table_exists(con, "_fused_inc_base")
            else ""
        )
        con.execute(
            f"INSERT INTO _fused_inc_new_cids SELECT nb.cluster_id FROM _fused_inc_new_cids_batch nb WHERE NOT EXISTS (SELECT 1 FROM _fused_inc_new_cids e WHERE e.cluster_id = nb.cluster_id){anti_base}"  # noqa: S608
        )
    finally:
        su.drop_rel(con, "_fused_inc_new_cids_batch")


def _stage_unpersisted_incremental(
    con: duckdb.DuckDBPyConnection,
    assigned: list[dict[str, Any]],
    bridges: list[dict[str, Any]],
    clusters_table: str,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    update_active: bool,
) -> None:
    if bridges:
        _stage_pending_bridge_uids(con, bridges, src_canon_map, is_ms=is_ms)
    if assigned:
        merge_sql = _stage_incremental_overlay(
            con, assigned, clusters_table, is_ms=is_ms, source_canon_map=src_canon_map, update_active=update_active
        )
        _stage_in_job_new_cids(con, assigned)
        targets = {clusters_table, "clusters"} if (clusters_table != "clusters" and update_active) else {clusters_table}
        for tbl in targets:
            clean_t = su.unquote_identifier(tbl)
            q_t = su.escape_identifier(clean_t)
            if (
                con.execute(
                    "SELECT 1 FROM duckdb_tables() WHERE schema_name = 'main' AND table_name = ? LIMIT 1", [clean_t]
                ).fetchone()
                is not None
            ):
                con.execute(f"DROP TABLE IF EXISTS {q_t}")
            con.execute(f"CREATE OR REPLACE VIEW {q_t} AS\n{merge_sql}")
