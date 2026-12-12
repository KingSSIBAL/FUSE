"""Incremental overlay staging, bridge candidate serialization, and staging rollback."""

from __future__ import annotations

import contextlib
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import (
    _clusters_uid_sql,
    _finite_match_weight,
    _lower_pfx,
    _normalize_uid_col_sql,
    _register_arrow_temp_table,
    _should_mount_active_clusters,
    _table_exists,
)
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import BridgeResolution, Job, canonical_model_version_id

if TYPE_CHECKING:
    import duckdb

    from fused_engine.storage.store import ProjectStore

_EDGE_OVERLAY_SCHEMA = pa.schema(
    [
        ("source_dataset_l", pa.string()),
        ("unique_id_l", pa.string()),
        ("qual_uid_l", pa.string()),
        ("source_dataset_r", pa.string()),
        ("unique_id_r", pa.string()),
        ("qual_uid_r", pa.string()),
        ("match_weight", pa.float64()),
        ("match_probability", pa.float64()),
    ]
)

_RESCORED_UIDS_SCHEMA = pa.schema([("qual_uid", pa.string()), ("bare_uid", pa.string())])


def _parse_bridge_candidates(raw: Sequence[Any] | None) -> tuple[list[str], dict[str, float]]:
    cids: list[str] = []
    weights: dict[str, float] = {}
    seen: set[str] = set()
    for item in raw or ():
        cid = str(item.get("id", "")).strip() if isinstance(item, Mapping) else str(item).strip()
        if not cid:
            continue
        if cid not in seen:
            seen.add(cid)
            cids.append(cid)
        if (
            isinstance(item, Mapping)
            and isinstance(w := item.get("weight"), (int, float))
            and not isinstance(w, bool)
            and math.isfinite(float(w))
        ):
            weights[cid] = round(float(w), 4)
    return cids, weights


def _serialize_bridge_candidates(bridge: Mapping[str, Any]) -> list[Any]:
    raw_cands = bridge.get("candidate_cluster_ids") or ()
    mw = bridge.get("match_weights")
    if not isinstance(mw, Mapping) or not mw:
        return list(raw_cands)
    out: list[Any] = []
    for item in raw_cands:
        if isinstance(item, Mapping):
            out.append(dict(item))
        elif (cid := str(item)) in mw:
            out.append({"id": cid, "weight": round(float(mw[cid]), 4)})
        else:
            out.append(cid)
    return out


def _persist_bridge_resolutions(
    store: ProjectStore,
    bridges_created: list[dict[str, Any]],
    record_count: int,
    *,
    job_id: str | None = None,
    model_version: str = "v0001",
) -> tuple[list[str], str | None]:
    created_ids: list[str] = []
    created_job: list[str] = []
    if bridges_created and hasattr(store, "uow"):
        canon_mv = canonical_model_version_id(model_version)

        @retriable_uow()
        def _save_bridges() -> None:
            created_ids.clear()
            created_job.clear()
            with store.uow() as session:
                inc_jid = job_id or f"inc_{uuid.uuid4().hex[:12]}"
                if not job_id:
                    session.add(
                        Job(
                            id=inc_jid,
                            kind="match_incremental",
                            params_json={"record_count": record_count, "model_version": canon_mv},
                            status="done",
                            progress=1.0,
                        )
                    )
                    session.flush()
                    created_job.append(inc_jid)
                elif (ex_job := session.get(Job, job_id)) is not None:
                    ex_job.params_json = {**(ex_job.params_json or {}), "model_version": canon_mv}
                    session.add(ex_job)
                for b in bridges_created:
                    row = BridgeResolution(
                        incremental_job_id=inc_jid,
                        uid=b["uid"],
                        src=b["src"],
                        candidate_cluster_ids_json=_serialize_bridge_candidates(b),
                        status="pending",
                    )
                    session.add(row)
                    session.flush()
                    created_ids.append(str(row.id))

        _save_bridges()
    return created_ids, (created_job[0] if created_job else None)


def _init_inc_base(
    con: duckdb.DuckDBPyConnection,
    clusters_table: str,
    *,
    is_ms: bool,
    source_canon_map: Mapping[str, str] | None,
    update_active: bool,
) -> bool:
    if _table_exists(con, "_fused_inc_base"):
        return True
    v_row = con.execute(
        "SELECT sql FROM duckdb_views() WHERE schema_name = 'main' AND view_name = ?", [clusters_table]
    ).fetchone()
    if v_row and v_row[0]:
        if m := re.search(r"\bAS\b\s*", v_sql := str(v_row[0]).strip().rstrip(";"), re.IGNORECASE):
            select_sql = " ".join(v_sql[m.end() :].strip().split())
            v_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
            su.drop_rel(con, "_fused_inc_base")
            if "source_dataset" in v_cols or "unique_id" in v_cols:
                con.execute(
                    f"CREATE TABLE _fused_inc_base AS\nSELECT CAST(cluster_id AS VARCHAR) AS cluster_id, {_clusters_uid_sql(v_cols, is_ms=is_ms, source_canon_map=source_canon_map)} AS unique_id FROM ({select_sql}) _b"
                )
            else:
                con.execute(f"CREATE TABLE _fused_inc_base AS\n{select_sql}")
            return True
    elif (
        t_row := con.execute(
            "SELECT COUNT(*) FROM duckdb_tables() WHERE schema_name = 'main' AND table_name = ?", [clusters_table]
        ).fetchone()
    ) and int(t_row[0]) > 0:
        if clusters_table != "clusters" and update_active:
            su.drop_rel(con, "clusters")
        t_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
        con.execute(f"ALTER TABLE {su.escape_identifier(clusters_table)} RENAME TO _fused_inc_base_tbl")
        con.execute(
            f"CREATE OR REPLACE VIEW _fused_inc_base AS\nSELECT CAST(cluster_id AS VARCHAR) AS cluster_id, {_clusters_uid_sql(t_cols, is_ms=is_ms, source_canon_map=source_canon_map)} AS unique_id\nFROM _fused_inc_base_tbl"
        )
        return True
    return False


def _stage_incremental_overlay(
    con: duckdb.DuckDBPyConnection,
    new_clusters_assigned: list[dict[str, Any]],
    clusters_table: str,
    *,
    is_ms: bool = False,
    source_canon_map: Mapping[str, str] | None = None,
    update_active: bool = True,
) -> str:
    has_base = _init_inc_base(
        con, clusters_table, is_ms=is_ms, source_canon_map=source_canon_map, update_active=update_active
    )
    con.execute("CREATE TABLE IF NOT EXISTS _fused_inc_overlay (cluster_id VARCHAR, unique_id VARCHAR)")
    use_cmp = is_ms or bool(source_canon_map)
    if new_clusters_assigned:
        by_uid = (
            dict(
                {
                    _lower_pfx(str(a["unique_id"]), is_ms=is_ms, source_canon_map=source_canon_map): (
                        str(a["unique_id"]),
                        str(a["cluster_id"]),
                    )
                    for a in new_clusters_assigned
                }.values()
            )
            if use_cmp
            else {str(a["unique_id"]): str(a["cluster_id"]) for a in new_clusters_assigned}
        )
        _register_arrow_temp_table(
            con,
            "_fused_inc_new_assigned",
            {"unique_id": list(by_uid.keys()), "cluster_id": list(by_uid.values())},
            pa.schema([("unique_id", pa.string()), ("cluster_id", pa.string())]),
        )
        del_cond = (
            f"{_normalize_uid_col_sql('_fused_inc_overlay.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)} = {_normalize_uid_col_sql('b.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)}"
            if use_cmp
            else "_fused_inc_overlay.unique_id = b.unique_id"
        )
        try:
            con.execute(
                f"DELETE FROM _fused_inc_overlay USING _fused_inc_new_assigned b WHERE {del_cond}; INSERT INTO _fused_inc_overlay SELECT cluster_id, unique_id FROM _fused_inc_new_assigned;"  # noqa: S608
            )
        finally:
            su.drop_rel(con, "_fused_inc_new_assigned")
    anti_cond = (
        f"{_normalize_uid_col_sql('b.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)} = {_normalize_uid_col_sql('o.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)}"
        if use_cmp
        else "CAST(b.unique_id AS VARCHAR) = o.unique_id"
    )
    return (
        f"SELECT cluster_id, unique_id FROM _fused_inc_overlay\nUNION ALL\nSELECT CAST(b.cluster_id AS VARCHAR) AS cluster_id, CAST(b.unique_id AS VARCHAR) AS unique_id\nFROM _fused_inc_base b\nANTI JOIN _fused_inc_overlay o ON {anti_cond}"  # noqa: S608
        if has_base
        else "SELECT cluster_id, unique_id FROM _fused_inc_overlay"
    )


def _stage_rescored_uids(
    con: duckdb.DuckDBPyConnection,
    rescored_pairs: Sequence[tuple[str, str]],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
) -> None:
    if not rescored_pairs:
        return
    con.execute("CREATE TABLE IF NOT EXISTS _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR)")
    use_cmp = is_ms or bool(src_canon_map)
    dedup = {
        (_lower_pfx(q_u, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else q_u): (q_u, b_u)
        for q_u, b_u in rescored_pairs
    }
    vals = list(dedup.values())
    _register_arrow_temp_table(
        con,
        "_fused_inc_rescored_batch",
        {"qual_uid": [v[0] for v in vals], "bare_uid": [v[1] for v in vals]},
        _RESCORED_UIDS_SCHEMA,
    )
    try:
        r_cmp = (
            _normalize_uid_col_sql("_fused_inc_rescored_uids.qual_uid", src_canon_map, lower_pfx=True, is_ms=is_ms)
            if use_cmp
            else "_fused_inc_rescored_uids.qual_uid"
        )
        b_cmp = (
            _normalize_uid_col_sql("b.qual_uid", src_canon_map, lower_pfx=True, is_ms=is_ms)
            if use_cmp
            else "b.qual_uid"
        )
        con.execute(
            f"DELETE FROM _fused_inc_rescored_uids USING _fused_inc_rescored_batch b WHERE {r_cmp} = {b_cmp}; INSERT INTO _fused_inc_rescored_uids SELECT qual_uid, bare_uid FROM _fused_inc_rescored_batch;"  # noqa: S608
        )
        if _table_exists(con, "_fused_inc_edges_overlay"):
            ol_cmp = (
                _normalize_uid_col_sql(
                    "_fused_inc_edges_overlay.qual_uid_l", src_canon_map, lower_pfx=True, is_ms=is_ms
                )
                if use_cmp
                else "_fused_inc_edges_overlay.unique_id_l"
            )
            or_cmp = (
                _normalize_uid_col_sql(
                    "_fused_inc_edges_overlay.qual_uid_r", src_canon_map, lower_pfx=True, is_ms=is_ms
                )
                if use_cmp
                else "_fused_inc_edges_overlay.unique_id_r"
            )
            con.execute(
                f"DELETE FROM _fused_inc_edges_overlay USING _fused_inc_rescored_batch b WHERE {ol_cmp} = {b_cmp} OR {or_cmp} = {b_cmp}"  # noqa: S608
            )
    finally:
        su.drop_rel(con, "_fused_inc_rescored_batch")


def _infer_overlay_multisource(
    rows: Sequence[tuple[str, str, str, str, str, str, float, float]],
    src_canon_map: Mapping[str, str] | None,
    is_ms: bool | None,
) -> bool:
    if is_ms is not None:
        return is_ms
    if src_canon_map:
        return True
    return any(r[2] != r[1] or r[5] != r[4] or ":" in r[2] or ":" in r[5] for r in rows)


def _dedup_overlay_rows(
    rows: Sequence[tuple[str, str, str, str, str, str, float, float]],
    src_canon_map: Mapping[str, str] | None,
    *,
    eff_ms: bool,
    use_cmp: bool,
) -> list[tuple[str, str, str, str, str, str, float, float]]:
    dedup: dict[tuple[str, str], tuple[str, str, str, str, str, str, float, float]] = {}
    for r in rows:
        if _finite_match_weight(r[6]) is None:
            continue
        kl = _lower_pfx(r[2], is_ms=eff_ms, source_canon_map=src_canon_map) if use_cmp else r[2]
        kr = _lower_pfx(r[5], is_ms=eff_ms, source_canon_map=src_canon_map) if use_cmp else r[5]
        k = (kl, kr) if kl <= kr else (kr, kl)
        if k not in dedup or r[6] >= dedup[k][6]:
            dedup[k] = r
    return list(dedup.values())


def _stage_incremental_edges_overlay(
    con: duckdb.DuckDBPyConnection,
    rows: Sequence[tuple[str, str, str, str, str, str, float, float]],
    src_canon_map: Mapping[str, str] | None = None,
    *,
    is_ms: bool | None = None,
) -> None:
    if not rows:
        return
    con.execute(
        "CREATE TABLE IF NOT EXISTS _fused_inc_edges_overlay "
        "(source_dataset_l VARCHAR, unique_id_l VARCHAR, qual_uid_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, qual_uid_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
    )
    eff_ms = _infer_overlay_multisource(rows, src_canon_map, is_ms)
    use_cmp = eff_ms or bool(src_canon_map)
    vals = _dedup_overlay_rows(rows, src_canon_map, eff_ms=eff_ms, use_cmp=use_cmp)
    cols = [f.name for f in _EDGE_OVERLAY_SCHEMA]
    _register_arrow_temp_table(
        con, "_fused_inc_edges_batch", {c: [v[i] for v in vals] for i, c in enumerate(cols)}, _EDGE_OVERLAY_SCHEMA
    )
    o_ul = (
        _normalize_uid_col_sql("_fused_inc_edges_overlay.qual_uid_l", src_canon_map, lower_pfx=True, is_ms=eff_ms)
        if use_cmp
        else "_fused_inc_edges_overlay.qual_uid_l"
    )
    o_ur = (
        _normalize_uid_col_sql("_fused_inc_edges_overlay.qual_uid_r", src_canon_map, lower_pfx=True, is_ms=eff_ms)
        if use_cmp
        else "_fused_inc_edges_overlay.qual_uid_r"
    )
    b_ul = (
        _normalize_uid_col_sql("b.qual_uid_l", src_canon_map, lower_pfx=True, is_ms=eff_ms)
        if use_cmp
        else "b.qual_uid_l"
    )
    b_ur = (
        _normalize_uid_col_sql("b.qual_uid_r", src_canon_map, lower_pfx=True, is_ms=eff_ms)
        if use_cmp
        else "b.qual_uid_r"
    )
    try:
        con.execute(
            f"DELETE FROM _fused_inc_edges_overlay USING _fused_inc_edges_batch b "  # noqa: S608
            f"WHERE LEAST({o_ul}, {o_ur}) = LEAST({b_ul}, {b_ur}) "
            f"AND GREATEST({o_ul}, {o_ur}) = GREATEST({b_ul}, {b_ur}); "
            f"INSERT INTO _fused_inc_edges_overlay SELECT {', '.join(cols)} FROM _fused_inc_edges_batch;"
        )
    finally:
        su.drop_rel(con, "_fused_inc_edges_batch")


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


def _drop_inc_tf_tables(con: duckdb.DuckDBPyConnection) -> None:
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    with contextlib.suppress(Exception):
        for (tbl,) in raw_con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE STARTS_WITH(table_name, '_fused_inc_tf_')"
        ).fetchall():
            su.drop_rel(raw_con, str(tbl))


def _drop_cluster_staging_rels(con: duckdb.DuckDBPyConnection) -> None:
    for obj in ("_fused_inc_new_assigned", "_fused_inc_base", "_fused_inc_base_tbl", "_fused_inc_overlay"):
        su.drop_rel(con, obj)


def _drop_incremental_staging_rels(con: duckdb.DuckDBPyConnection) -> None:
    _drop_cluster_staging_rels(con)
    for obj in (
        "_fused_inc_edges_batch",
        "_fused_inc_edges_overlay",
        "_fused_inc_rescored_batch",
        "_fused_inc_rescored_uids",
        "_fused_inc_bridge_uids",
        "_fused_inc_new_cids",
    ):
        su.drop_rel(con, obj)
    _drop_inc_tf_tables(con)


def _restore_base_tbl(con: duckdb.DuckDBPyConnection, clusters_table: str, *, update_active: bool = True) -> bool:
    bt = con.execute(
        "SELECT COUNT(*) FROM duckdb_tables() WHERE schema_name = 'main' AND table_name = '_fused_inc_base_tbl'"
    ).fetchone()
    if not (bt and int(bt[0]) > 0):
        return False
    if clusters_table != "clusters" and update_active:
        su.drop_rel(con, "clusters")
    su.drop_rel(con, clusters_table)
    con.execute(f"ALTER TABLE _fused_inc_base_tbl RENAME TO {su.escape_identifier(clusters_table)}")
    return True


def _restore_base_view(
    raw_con: duckdb.DuckDBPyConnection, store: ProjectStore, clusters_table: str, *, update_active: bool, in_mem: bool
) -> None:
    for tbl in {clusters_table, "clusters"} if update_active else {clusters_table}:
        su.drop_rel(raw_con, tbl)
    if not in_mem and hasattr(store, "hydrate_views"):
        store.hydrate_views(con=raw_con)
    if not su.table_exists(raw_con, clusters_table):
        raw_con.execute(
            f"CREATE OR REPLACE TABLE {su.escape_identifier(clusters_table)} AS {su.project_select_sql(raw_con, '_fused_inc_base')}"
        )
    if clusters_table != "clusters" and update_active and not su.table_exists(raw_con, "clusters"):
        raw_con.execute(f'CREATE OR REPLACE VIEW "clusters" AS {su.project_select_sql(raw_con, clusters_table)}')


def rollback_incremental_staging(
    con: duckdb.DuckDBPyConnection, store: ProjectStore, *, clusters_table: str = "clusters"
) -> None:
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    in_mem = getattr(store, "in_memory", True)
    update_active = _should_mount_active_clusters(store, clusters_table)
    targets = {clusters_table, "clusters"} if update_active else {clusters_table}
    try:
        if _restore_base_tbl(raw_con, clusters_table, update_active=update_active):
            if clusters_table != "clusters" and update_active:
                raw_con.execute(
                    f'CREATE OR REPLACE VIEW "clusters" AS {su.project_select_sql(raw_con, clusters_table)}'
                )
        elif su.table_exists(raw_con, "_fused_inc_base"):
            _restore_base_view(raw_con, store, clusters_table, update_active=update_active, in_mem=in_mem)
        elif su.table_exists(raw_con, "_fused_inc_overlay"):
            for tbl in targets:
                su.drop_rel(raw_con, tbl)
    finally:
        _drop_incremental_staging_rels(raw_con)
