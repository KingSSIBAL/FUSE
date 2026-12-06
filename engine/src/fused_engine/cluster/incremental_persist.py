"""Incremental overlay staging, edge/cluster Parquet persistence, SQLite bridges, and rollback."""

from __future__ import annotations

import contextlib
import logging
import math
import re
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import delete

from fused_engine import sqlutil as su
from fused_engine.splink_layer.predict import canonical_pair_id_sql
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import (
    BridgeResolution,
    ClusterTombstone,
    Job,
    canonical_model_version_id,
    resolve_model_version,
    version_variants,
)
from fused_engine.storage.store import _scored_bases, _ver_key

from .incremental_common import (
    _clusters_uid_sql,
    _detect_multisource,
    _effective_source_canon_map,
    _lower_pfx,
    _normalize_uid_col_sql,
    _qualify_uid_sql,
    _register_arrow_temp_table,
    _should_mount_active_clusters,
    _table_exists,
)
from .incremental_drift import (
    DriftMonitorStep,
    SequentialEC2STMonitor,
    compute_prior_shift_bits,
    update_online_em_m_gated,
)

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb

    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)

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

_FIXED_EDGE_COL_SQL: dict[str, str] = {
    "source_dataset_l": "o.source_dataset_l",
    "source_dataset_r": "o.source_dataset_r",
    "match_weight": "o.match_weight",
    "match_probability": "o.match_probability",
    "probability": "o.match_probability",
    "match_key": "'0'::VARCHAR",
    "pair_id": canonical_pair_id_sql("o.source_dataset_l", "o.unique_id_l", "o.source_dataset_r", "o.unique_id_r"),
}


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


def _edge_id_sql_type(ctype: str, *, allow_int_uid: bool) -> str:
    return ctype if (allow_int_uid or "INT" not in ctype.strip().upper()) else "VARCHAR"


def _edge_overlay_col_expr(
    cname: str,
    ctype: str,
    *,
    uid_l_col: str = "unique_id_l",
    uid_r_col: str = "unique_id_r",
    is_ms: bool,
    has_src_cols: bool,
    allow_int_uid: bool,
) -> str:
    col_l, qc = cname.lower(), su.escape_identifier(cname)
    if fixed := _FIXED_EDGE_COL_SQL.get(col_l):
        return f"{fixed} AS {qc}"
    uid_l = "o.unique_id_l" if (not is_ms or has_src_cols) else "o.qual_uid_l"
    uid_r = "o.unique_id_r" if (not is_ms or has_src_cols) else "o.qual_uid_r"
    id_type = _edge_id_sql_type(ctype, allow_int_uid=allow_int_uid)
    jk_type = "VARCHAR" if is_ms else id_type
    if col_l == "join_key_l":
        return f"TRY_CAST({"o.source_dataset_l || '-__-' || o.unique_id_l" if is_ms else uid_l} AS {jk_type}) AS {qc}"
    if col_l == "join_key_r":
        return f"TRY_CAST({"o.source_dataset_r || '-__-' || o.unique_id_r" if is_ms else uid_r} AS {jk_type}) AS {qc}"
    if col_l in (uid_l_col.lower(), "unique_id_l"):
        return f"TRY_CAST({uid_l} AS {id_type}) AS {qc}"
    if col_l in (uid_r_col.lower(), "unique_id_r"):
        return f"TRY_CAST({uid_r} AS {id_type}) AS {qc}"
    return f"NULL::{ctype} AS {qc}"


def _overlay_allows_bigint_uids(con: duckdb.DuckDBPyConnection, *, is_ms: bool = False, has_src: bool = True) -> bool:
    ul_c, ur_c = ("qual_uid_l", "qual_uid_r") if (is_ms and not has_src) else ("unique_id_l", "unique_id_r")
    row = con.execute(
        f"SELECT 1 FROM _fused_inc_edges_overlay WHERE TRY_CAST({ul_c} AS BIGINT) IS NULL OR TRY_CAST({ur_c} AS BIGINT) IS NULL LIMIT 1"  # noqa: S608
    ).fetchone()
    return row is None


def _widen_physical_edge_id_cols(
    con: duckdb.DuckDBPyConnection,
    q_tbl: str,
    desc: list[tuple[str, str]],
    el: str,
    er: str,
    *,
    is_ms: bool,
    allow_int: bool,
) -> list[tuple[str, str]]:
    id_cols = {el.lower(), er.lower(), "unique_id_l", "unique_id_r", "join_key_l", "join_key_r"}
    updated: list[tuple[str, str]] = []
    for c, ct in desc:
        cl = c.lower()
        need_widen = (
            cl in id_cols
            and "INT" in ct.strip().upper()
            and (not allow_int or (is_ms and cl in ("join_key_l", "join_key_r")))
        )
        if need_widen:
            con.execute(f"ALTER TABLE {q_tbl} ALTER COLUMN {su.escape_identifier(c)} SET DATA TYPE VARCHAR")
            updated.append((c, "VARCHAR"))
        else:
            updated.append((c, ct))
    return updated


def _edge_table_endpoint_cmp_sql(
    alias: str, q_col: str, side: str, src_canon_map: Mapping[str, str], *, is_ms: bool, has_src: bool
) -> str:
    col_ref = f"{alias}.{q_col}"
    if is_ms and has_src:
        return _qualify_uid_sql(col_ref, f"{alias}.source_dataset_{side}", src_canon_map, lower_pfx=True, is_ms=True)
    if is_ms or src_canon_map:
        return _normalize_uid_col_sql(col_ref, src_canon_map, lower_pfx=True, is_ms=is_ms)
    return f"CAST({col_ref} AS VARCHAR)"


def _edge_pair_match_cond(
    alias: str, q_el: str, q_er: str, src_canon_map: Mapping[str, str], *, is_ms: bool, has_src: bool
) -> str:
    t_ul = _edge_table_endpoint_cmp_sql(alias, q_el, "l", src_canon_map, is_ms=is_ms, has_src=has_src)
    t_ur = _edge_table_endpoint_cmp_sql(alias, q_er, "r", src_canon_map, is_ms=is_ms, has_src=has_src)
    use_cmp = is_ms or bool(src_canon_map)
    o_ul = (
        _normalize_uid_col_sql("o.qual_uid_l", src_canon_map, lower_pfx=True, is_ms=is_ms)
        if use_cmp
        else "o.unique_id_l"
    )
    o_ur = (
        _normalize_uid_col_sql("o.qual_uid_r", src_canon_map, lower_pfx=True, is_ms=is_ms)
        if use_cmp
        else "o.unique_id_r"
    )
    return f"LEAST({t_ul}, {t_ur}) = LEAST({o_ul}, {o_ur}) AND GREATEST({t_ul}, {t_ur}) = GREATEST({o_ul}, {o_ur})"


def _edge_rescored_match_cond(
    alias: str, q_el: str, q_er: str, src_canon_map: Mapping[str, str], *, is_ms: bool, has_src: bool
) -> str:
    t_ul = _edge_table_endpoint_cmp_sql(alias, q_el, "l", src_canon_map, is_ms=is_ms, has_src=has_src)
    t_ur = _edge_table_endpoint_cmp_sql(alias, q_er, "r", src_canon_map, is_ms=is_ms, has_src=has_src)
    r_u = (
        _normalize_uid_col_sql("r.qual_uid", src_canon_map, lower_pfx=True, is_ms=is_ms)
        if (is_ms or src_canon_map)
        else "r.bare_uid"
    )
    return f"{t_ul} = {r_u} OR {t_ur} = {r_u}"


def _append_edges_to_physical_table(
    con: duckdb.DuckDBPyConnection,
    tbl: str,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    has_overlay: bool,
    has_rescored: bool,
) -> None:
    desc = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {su.escape_identifier(tbl)}").fetchall()]
    col_low = {c.lower() for c, _ in desc}
    has_src = {"source_dataset_l", "source_dataset_r"} <= col_low
    el = su.resolve_pair_id_col([c for c, _ in desc], "l")
    er = su.resolve_pair_id_col([c for c, _ in desc], "r")
    if not el or not er:
        return
    q_tbl, q_el, q_er = su.escape_identifier(tbl), su.escape_identifier(el), su.escape_identifier(er)
    if has_rescored:
        r_cond = _edge_rescored_match_cond(q_tbl, q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)
        con.execute(f"DELETE FROM {q_tbl} USING _fused_inc_rescored_uids r WHERE {r_cond}")  # noqa: S608
    if not has_overlay:
        return
    allow_int = _overlay_allows_bigint_uids(con, is_ms=is_ms, has_src=has_src)
    desc = _widen_physical_edge_id_cols(con, q_tbl, desc, el, er, is_ms=is_ms, allow_int=allow_int)
    projs = ", ".join(
        _edge_overlay_col_expr(
            c, ct, uid_l_col=el, uid_r_col=er, is_ms=is_ms, has_src_cols=has_src, allow_int_uid=allow_int
        )
        for c, ct in desc
    )
    pair_cond = _edge_pair_match_cond(q_tbl, q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)
    con.execute(
        f"DELETE FROM {q_tbl} USING _fused_inc_edges_overlay o WHERE {pair_cond}; INSERT INTO {q_tbl} SELECT {projs} FROM _fused_inc_edges_overlay o;"  # noqa: S608
    )


def _find_version_scored_dir(store: ProjectStore, model_version: str, cfg: Mapping[str, Any] | None) -> Path:
    pdir = store.pairs_dir
    ah = str((cfg or {}).get("active_blocking_hash") or "").strip()
    v_tags = set(version_variants(model_version))
    if pdir.is_dir():
        candidates = [
            vd for b in _scored_bases(pdir, ah or None) for vd in b.iterdir() if vd.is_dir() and vd.name in v_tags
        ]
        if candidates:
            return max(candidates, key=lambda d: (_ver_key(d), str(d)))
    return pdir / (ah or "incremental") / "scored" / canonical_model_version_id(model_version)


def _mount_version_scored_views(
    con: duckdb.DuckDBPyConnection, store: ProjectStore, vd: Path, *, update_active: bool
) -> None:
    raw_con = getattr(con, "_raw", con)
    v_rel = f"scored_{vd.name}"
    all_pqs = [f for f in sorted(vd.glob("*.parquet")) if f.is_file() and su.is_valid_parquet(f)]
    if not all_pqs:
        su.drop_rel(raw_con, v_rel)
        return
    v_sql = f"SELECT * FROM read_parquet([{', '.join(su.sql_str(p.resolve()) for p in all_pqs)}], union_by_name=true)"  # noqa: S608
    _replace_view_atomic(raw_con, v_rel, v_sql)
    if update_active:
        _replace_view_atomic(raw_con, "scored_pairs", v_sql)
        if hasattr(store, "set_table_count"):
            store.set_table_count("scored_pairs", sum(pq.read_metadata(f).num_rows for f in all_pqs))


@dataclass
class _PersistBackupState:
    tok: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    parquet_backups: list[tuple[Path, Path | None]] = field(default_factory=list)
    scored_dir: Path | None = None
    inmem_cl_snap: str | None = None
    created_bridge_ids: list[str] = field(default_factory=list)
    created_tombstone_ids: list[int] = field(default_factory=list)
    created_job_id: str | None = None
    drift_model_version: str | None = None
    prev_drift_telemetry: dict[str, Any] | None = None
    drift_telemetry_persisted: bool = False

    def stage_parquet(self, target_pq: Path) -> None:
        if any(t == target_pq for t, _ in self.parquet_backups):
            return
        if target_pq.is_file():
            bak_pq = target_pq.with_name(f".{target_pq.name}.{self.tok}.bak")
            shutil.copyfile(target_pq, bak_pq)
            self.parquet_backups.append((target_pq, bak_pq))
        else:
            self.parquet_backups.append((target_pq, None))


def _prune_touched_scored_parquet(
    con: duckdb.DuckDBPyConnection,
    pq_path: Path,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    has_overlay: bool,
    has_rescored: bool,
    backup: _PersistBackupState | None = None,
) -> bool:
    pq_sql = su.sql_str(pq_path.resolve())
    col_names = [str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({pq_sql})").fetchall()]  # noqa: S608
    q_el = su.escape_identifier(su.resolve_pair_id_col(col_names, "l") or "unique_id_l")
    q_er = su.escape_identifier(su.resolve_pair_id_col(col_names, "r") or "unique_id_r")
    has_src = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c in col_names}
    checks = [
        *(
            f"EXISTS (SELECT 1 FROM _fused_inc_rescored_uids r WHERE {_edge_rescored_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)})"  # noqa: S608
            for _ in (1,)
            if has_rescored
        ),
        *(
            f"EXISTS (SELECT 1 FROM _fused_inc_edges_overlay o WHERE {_edge_pair_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)})"  # noqa: S608
            for _ in (1,)
            if has_overlay
        ),
    ]
    if (
        not checks
        or con.execute(f"SELECT 1 FROM read_parquet({pq_sql}) p WHERE {' OR '.join(checks)} LIMIT 1").fetchone() is None  # noqa: S608
    ):
        return False
    p_cols = ", ".join(f"p.{su.escape_identifier(c)}" for c in col_names)
    base_q = f"SELECT {p_cols} FROM read_parquet({pq_sql}) p"  # noqa: S608
    if has_rescored:
        base_q = f"{base_q} ANTI JOIN _fused_inc_rescored_uids r ON {_edge_rescored_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"
    if has_overlay:
        base_q = f"SELECT {p_cols} FROM ({base_q}) p ANTI JOIN _fused_inc_edges_overlay o ON {_edge_pair_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"  # noqa: S608
    tmp = "_fused_inc_sib_prune"
    try:
        con.execute(f"CREATE OR REPLACE TEMP TABLE {tmp} AS {base_q}")
        if backup is not None:
            backup.stage_parquet(pq_path)
        su.copy_parquet_atomic(
            con,
            f"SELECT {', '.join(su.escape_identifier(c) for c in col_names)} FROM {tmp}",  # noqa: S608
            pq_path,
        )
    finally:
        su.drop_rel(con, tmp)
    return True


def _default_inc_edge_desc(
    con: duckdb.DuckDBPyConnection, siblings: Sequence[Path], inc_pq: Path, *, had_inc: bool
) -> list[tuple[str, str]]:
    if siblings:
        return [
            (str(r[0]), str(r[1]))
            for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({su.sql_str(siblings[0].resolve())})").fetchall()  # noqa: S608
        ]
    if had_inc:
        return [
            (str(r[0]), str(r[1]))
            for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({su.sql_str(inc_pq.resolve())})").fetchall()  # noqa: S608
        ]
    return [
        ("unique_id_l", "VARCHAR"),
        ("unique_id_r", "VARCHAR"),
        ("source_dataset_l", "VARCHAR"),
        ("source_dataset_r", "VARCHAR"),
        ("match_weight", "DOUBLE"),
        ("match_probability", "DOUBLE"),
        ("match_key", "VARCHAR"),
        ("pair_id", "UBIGINT"),
    ]


def _write_merged_inc_edges_file(
    con: duckdb.DuckDBPyConnection,
    inc_pq: Path,
    siblings: Sequence[Path],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    has_overlay: bool,
    has_rescored: bool,
    had_inc: bool,
    backup: _PersistBackupState | None = None,
) -> None:
    desc = _default_inc_edge_desc(con, siblings, inc_pq, had_inc=had_inc)
    col_names = [c for c, _ in desc]
    el = su.resolve_pair_id_col(col_names, "l") or "unique_id_l"
    er = su.resolve_pair_id_col(col_names, "r") or "unique_id_r"
    has_src = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c in col_names}
    allow_int = _overlay_allows_bigint_uids(con, is_ms=is_ms, has_src=has_src) if has_overlay else True
    projs = ", ".join(
        _edge_overlay_col_expr(
            c, ct, uid_l_col=el, uid_r_col=er, is_ms=is_ms, has_src_cols=has_src, allow_int_uid=allow_int
        )
        for c, ct in desc
    )
    overlay_sql = f"SELECT {projs} FROM _fused_inc_edges_overlay o"  # noqa: S608
    prev_tmp = "_fused_inc_prev_edges"
    try:
        if had_inc:
            q_el, q_er = su.escape_identifier(el), su.escape_identifier(er)
            p_cols = ", ".join(f"p.{su.escape_identifier(c)}" for c in col_names)
            base_q = f"SELECT {p_cols} FROM read_parquet({su.sql_str(inc_pq.resolve())}) p"  # noqa: S608
            if has_rescored:
                base_q = f"{base_q} ANTI JOIN _fused_inc_rescored_uids r ON {_edge_rescored_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"
            if has_overlay:
                base_q = f"SELECT {p_cols} FROM ({base_q}) p ANTI JOIN _fused_inc_edges_overlay o ON {_edge_pair_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"  # noqa: S608
            con.execute(f"CREATE OR REPLACE TEMP TABLE {prev_tmp} AS {base_q}")
            new_sql = f"SELECT {', '.join(su.escape_identifier(c) for c in col_names)} FROM {prev_tmp}"  # noqa: S608
            if has_overlay:
                new_sql = f"{new_sql} UNION ALL BY NAME {overlay_sql}"
        else:
            new_sql = overlay_sql
        if backup is not None:
            backup.stage_parquet(inc_pq)
        su.copy_parquet_atomic(con, new_sql, inc_pq)
    finally:
        su.drop_rel(con, prev_tmp)


def _sibling_scored_parquets(vd: Path) -> list[Path]:
    if not vd.is_dir():
        return []
    return [
        f
        for f in sorted(vd.glob("*.parquet"))
        if f.is_file() and f.name != "incremental_edges.parquet" and su.is_valid_parquet(f)
    ]


def _write_incremental_edges_parquet(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    model_version: str,
    cfg: Mapping[str, Any] | None,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    update_active: bool,
    has_overlay: bool,
    has_rescored: bool,
    backup: _PersistBackupState | None = None,
) -> None:
    vd = _find_version_scored_dir(store, model_version, cfg)
    inc_pq = vd / "incremental_edges.parquet"
    had_inc = inc_pq.is_file() and su.is_valid_parquet(inc_pq)
    siblings = _sibling_scored_parquets(vd)
    if not has_overlay and not had_inc and not (has_rescored and siblings):
        return
    vd.mkdir(parents=True, exist_ok=True)
    if backup is not None:
        backup.scored_dir = vd
    pruned = [
        _prune_touched_scored_parquet(
            con, sib, src_canon_map, is_ms=is_ms, has_overlay=has_overlay, has_rescored=has_rescored, backup=backup
        )
        for sib in siblings
    ]
    if has_overlay or had_inc:
        _write_merged_inc_edges_file(
            con,
            inc_pq,
            siblings,
            src_canon_map,
            is_ms=is_ms,
            has_overlay=has_overlay,
            has_rescored=has_rescored,
            had_inc=had_inc,
            backup=backup,
        )
    if has_overlay or had_inc or any(pruned):
        _mount_version_scored_views(con, store, vd, update_active=update_active)


def _persist_inmem_scored_edges(
    con: duckdb.DuckDBPyConnection,
    model_version: str,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    update_active: bool,
    has_overlay: bool,
    has_rescored: bool,
) -> None:
    target_tbl = f"scored_{canonical_model_version_id(model_version)}"
    if not _table_exists(con, target_tbl):
        if not has_overlay:
            return
        con.execute(
            f"CREATE TABLE {su.escape_identifier(target_tbl)} (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
    _append_edges_to_physical_table(
        con, target_tbl, src_canon_map, is_ms=is_ms, has_overlay=has_overlay, has_rescored=has_rescored
    )
    if update_active and not _table_exists(con, "scored_pairs"):
        con.execute(f'CREATE OR REPLACE VIEW "scored_pairs" AS {su.project_select_sql(con, target_tbl)}')


def _nonempty_temp_table(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    if not _table_exists(con, name):
        return False
    row = con.execute(f"SELECT 1 FROM {su.escape_identifier(name)} LIMIT 1").fetchone()  # noqa: S608
    return row is not None


def _persist_incremental_scored_edges(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    existing_edges_table: str,
    model_version: str,
    cfg: Mapping[str, Any] | None,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    update_active: bool,
    backup: _PersistBackupState | None = None,
) -> None:
    has_overlay = _nonempty_temp_table(con, "_fused_inc_edges_overlay")
    has_rescored = _nonempty_temp_table(con, "_fused_inc_rescored_uids")
    if not has_overlay and not has_rescored:
        su.drop_rel(con, "_fused_inc_edges_overlay")
        su.drop_rel(con, "_fused_inc_rescored_uids")
        return
    try:
        phys_tables = {
            str(r[0])
            for r in con.execute("SELECT table_name FROM duckdb_tables() WHERE schema_name = 'main'").fetchall()
        }
        ver_cands = [f"scored_{v}" for v in version_variants(model_version)]
        phys_targets = [
            t
            for t in dict.fromkeys([*ver_cands, *((existing_edges_table, "scored_pairs") if update_active else ())])
            if t in phys_tables
        ]
        if phys_targets:
            for pt in phys_targets:
                _append_edges_to_physical_table(
                    con, pt, src_canon_map, is_ms=is_ms, has_overlay=has_overlay, has_rescored=has_rescored
                )
            return
        if existing_edges_table not in {"scored_pairs", *ver_cands}:
            return
        if not getattr(store, "in_memory", True) and hasattr(store, "pairs_dir"):
            _write_incremental_edges_parquet(
                con,
                store,
                model_version,
                cfg,
                src_canon_map,
                is_ms=is_ms,
                update_active=update_active,
                has_overlay=has_overlay,
                has_rescored=has_rescored,
                backup=backup,
            )
            return
        _persist_inmem_scored_edges(
            con,
            model_version,
            src_canon_map,
            is_ms=is_ms,
            update_active=update_active,
            has_overlay=has_overlay,
            has_rescored=has_rescored,
        )
    finally:
        su.drop_rel(con, "_fused_inc_edges_overlay")
        su.drop_rel(con, "_fused_inc_rescored_uids")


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


def _resolve_target_clusters_parquet(store: ProjectStore, clusters_table: str, model_version: str) -> Path:
    cache_dir = getattr(store, "cache_dir", store.project_dir / "cache")
    ver = canonical_model_version_id(model_version)
    existing_pq = next((p for v in version_variants(ver) if (p := cache_dir / f"clusters_{v}.parquet").is_file()), None)
    if clusters_table.startswith("clusters_"):
        cand_pq = cache_dir / f"{clusters_table}.parquet"
        return cand_pq if cand_pq.is_file() or existing_pq is None else existing_pq
    return existing_pq or (cache_dir / f"clusters_{ver}.parquet")


def _compute_overlay_tombstones(
    con: duckdb.DuckDBPyConnection, *, is_ms: bool, source_canon_map: Mapping[str, str] | None
) -> list[tuple[str, str | None, str]]:
    if not _table_exists(con, "_fused_inc_base") or not _nonempty_temp_table(con, "_fused_inc_overlay"):
        return []
    use_cmp = is_ms or bool(source_canon_map)
    uid_eq = (
        f"{_normalize_uid_col_sql('b.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)} = {_normalize_uid_col_sql('o.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)}"
        if use_cmp
        else "CAST(b.unique_id AS VARCHAR) = o.unique_id"
    )
    rows = con.execute(
        f"WITH touched AS (SELECT DISTINCT CAST(b.cluster_id AS VARCHAR) AS old_cid FROM _fused_inc_base b JOIN _fused_inc_overlay o ON {uid_eq}) "  # noqa: S608
        f"SELECT CAST(b.cluster_id AS VARCHAR) AS old_cid, COALESCE(o.cluster_id, CAST(b.cluster_id AS VARCHAR)) AS new_cid "
        f"FROM _fused_inc_base b JOIN touched t ON CAST(b.cluster_id AS VARCHAR) = t.old_cid LEFT JOIN _fused_inc_overlay o ON {uid_eq}"
    ).fetchall()
    by_old: dict[str, set[str]] = {}
    for old_c, new_c in rows:
        if old_c is not None:
            by_old.setdefault(str(old_c), set()).add(str(new_c))
    return classify_tombstone_events(by_old)


def classify_tombstone_events(by_old: Mapping[str, set[str]]) -> list[tuple[str, str | None, str]]:
    out: list[tuple[str, str | None, str]] = []
    for old_cid, new_set in sorted(by_old.items()):
        new_cids = sorted(new_set)
        if not new_cids:
            out.append((old_cid, None, "retire"))
        elif len(new_cids) == 1 and new_cids[0] != old_cid:
            out.append((old_cid, new_cids[0], "merge"))
        elif len(new_cids) >= 2:
            out.extend((old_cid, ncid, "split") for ncid in new_cids if ncid != old_cid)
    return out


def _persist_tombstones_and_drift_atomic(
    store: ProjectStore,
    tombstones: Sequence[tuple[str, str | None, str]],
    drift_telemetry: dict[str, Any] | None,
    *,
    batch_id: str,
    model_version: str,
) -> tuple[list[int], bool]:
    if (not tombstones and drift_telemetry is None) or not hasattr(store, "uow"):
        return [], False
    created_ids: list[int] = []
    drift_written = False

    @retriable_uow()
    def _save() -> None:
        nonlocal drift_written
        created_ids.clear()
        drift_written = False
        with store.uow() as session:
            for old_cid, new_cid, evt in tombstones:
                row = ClusterTombstone(
                    old_cluster_id=old_cid, new_cluster_id=new_cid, event_type=evt, batch_id=batch_id
                )
                session.add(row)
                session.flush()
                created_ids.append(int(row.id))
            if drift_telemetry is not None:
                mv = resolve_model_version(session, model_version)
                if mv is not None:
                    mv.metrics_json = {**(mv.metrics_json or {}), "drift_telemetry": drift_telemetry}
                    session.add(mv)
                    drift_written = True

    _save()
    return created_ids, drift_written


def _fetch_edge_drift_vectors(
    con: duckdb.DuckDBPyConnection, table_name: str, *, limit: int = 2000
) -> list[list[float]]:
    if not _table_exists(con, table_name):
        return []
    cols = {c.lower() for c in su.describe_cols(con, table_name)}
    if "match_weight" not in cols:
        return []
    mp_sql = (
        "COALESCE(match_probability, 1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0))))"
        if "match_probability" in cols
        else "1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0)))"
    )
    rows = con.execute(
        f"SELECT CAST(match_weight AS DOUBLE), CAST({mp_sql} AS DOUBLE) FROM {su.escape_identifier(table_name)} WHERE match_weight IS NOT NULL AND isfinite(match_weight) LIMIT {int(limit)}"  # noqa: S608
    ).fetchall()
    return [
        [float(r[0]), min(1.0, max(0.0, float(r[1])))]
        for r in rows
        if r[0] is not None and r[1] is not None and math.isfinite(float(r[0])) and math.isfinite(float(r[1]))
    ]


def _load_prev_drift_state(store: ProjectStore, model_version: str) -> dict[str, Any] | None:
    if not hasattr(store, "get_sqlite_session"):
        return None
    with contextlib.suppress(Exception), store.get_sqlite_session() as sess:
        mv = resolve_model_version(sess, model_version)
        if mv is not None and (mj := mv.metrics_json) and isinstance(dt := mj.get("drift_telemetry"), Mapping):
            return dict(dt)
    return None


def _count_relation_rows(con: duckdb.DuckDBPyConnection, table_name: str) -> int:
    if not _table_exists(con, table_name):
        return 0
    row = con.execute(f"SELECT COUNT(*) FROM {su.escape_identifier(table_name)}").fetchone()  # noqa: S608
    return int(row[0]) if row and row[0] is not None else 0


def _posterior_weighted_match_prob(vecs: Sequence[Sequence[float]]) -> float | None:
    sum_p = sum(v[1] for v in vecs)
    if sum_p <= 0.0:
        return None
    return sum(v[1] * v[1] for v in vecs) / sum_p


def _run_drift_ec2st(
    ref_vecs: list[list[float]], batch_vecs: list[list[float]]
) -> tuple[SequentialEC2STMonitor, DriftMonitorStep]:
    if not ref_vecs:
        mon = SequentialEC2STMonitor(
            batch_vecs, feature_names=("match_weight", "match_probability"), alpha=0.05, seed=42
        )
        return mon, DriftMonitorStep(step=0, e_value=1.0, wealth=1.0, accuracy=0.5, alarmed=False)
    mon = SequentialEC2STMonitor(ref_vecs, feature_names=("match_weight", "match_probability"), alpha=0.05, seed=42)
    if len(batch_vecs) >= 2:
        mid = len(batch_vecs) // 2
        mon.update(batch_vecs[:mid])
        step_res = mon.update(batch_vecs[mid:])
    else:
        step_res = mon.update(batch_vecs)
    return mon, step_res


def _compute_drift_telemetry(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    existing_edges_table: str,
    model_version: str,
    *,
    n_base_records: int = 0,
    n_curr_records: int = 0,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    batch_vecs = _fetch_edge_drift_vectors(con, "_fused_inc_edges_overlay")
    if not batch_vecs:
        return None, None
    ref_vecs = _fetch_edge_drift_vectors(con, existing_edges_table)
    prev_raw = _load_prev_drift_state(store, model_version)
    prev = prev_raw or {}
    prev_steps = int(prev.get("steps") or 0)
    prev_log_w = float(prev.get("log_wealth") or 0.0)
    prev_alarmed = bool(prev.get("alarmed", False))
    mon, step_res = _run_drift_ec2st(ref_vecs, batch_vecs)
    total_log_w = prev_log_w + mon.log_wealth
    total_wealth = math.exp(min(total_log_w, 700.0))
    alarmed = prev_alarmed or (total_log_w >= -math.log(0.05) - 1e-12)
    obs_m = _posterior_weighted_match_prob(batch_vecs)
    ref_m = _posterior_weighted_match_prob(ref_vecs) if ref_vecs else None
    raw_m_hat = prev.get("online_em_m_hat")
    prev_m_hat = (
        float(raw_m_hat)
        if isinstance(raw_m_hat, (int, float))
        else (ref_m if ref_m is not None else (obs_m if obs_m is not None else 0.0))
    )
    m_new, em_accepted = update_online_em_m_gated(prev_m_hat, obs_m if obs_m is not None else 0.0, prev_steps)
    telemetry: dict[str, Any] = {
        "steps": prev_steps + 1,
        "e_value": round(float(step_res.e_value), 6),
        "wealth": round(float(total_wealth), 6),
        "log_wealth": round(float(total_log_w), 6),
        "alarm_threshold": round(float(mon.alarm_threshold), 4),
        "accuracy": round(float(step_res.accuracy), 4),
        "alarmed": alarmed,
        "online_em_m_hat": round(float(m_new), 6),
        "online_em_accepted": bool(em_accepted),
        "prior_shift_bits": round(float(compute_prior_shift_bits(n_base_records, n_curr_records)), 4),
        "top_drift_features": [
            {"feature": name, "weight": round(float(w), 4)} for name, w in mon.top_drift_features(k=2)
        ],
        "updated_at": datetime.now(UTC).isoformat(),
    }
    return telemetry, prev_raw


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
    had_disk_clusters = False
    for target_pq, bak_pq in reversed(backup.parquet_backups):
        if bak_pq is not None and bak_pq.is_file():
            with contextlib.suppress(Exception):
                su.replace_atomic(bak_pq, target_pq)
            if target_pq.name.startswith("clusters_"):
                had_disk_clusters = True
        else:
            with contextlib.suppress(OSError):
                target_pq.unlink(missing_ok=True)
    return had_disk_clusters


def _restore_drift_telemetry_in_session(sess: Any, backup: _PersistBackupState) -> None:
    if not backup.drift_telemetry_persisted or not backup.drift_model_version:
        return
    mv = resolve_model_version(sess, backup.drift_model_version)
    if mv is None:
        return
    mj = dict(mv.metrics_json or {})
    if backup.prev_drift_telemetry is not None:
        mj["drift_telemetry"] = backup.prev_drift_telemetry
    else:
        mj.pop("drift_telemetry", None)
    mv.metrics_json = mj
    sess.add(mv)


def _rollback_sqlite_bridges(store: ProjectStore, backup: _PersistBackupState) -> None:
    if (
        not backup.created_bridge_ids and not backup.created_tombstone_ids and not backup.drift_telemetry_persisted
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
    for _, bak_pq in backup.parquet_backups:
        if bak_pq is not None:
            with contextlib.suppress(OSError):
                bak_pq.unlink(missing_ok=True)
    if backup.inmem_cl_snap:
        su.drop_rel(raw_con, backup.inmem_cl_snap)
    su.drop_rel(raw_con, "_fused_inc_bridge_uids")
    su.drop_rel(raw_con, "_fused_inc_new_cids")
    _drop_inc_tf_tables(raw_con)


def _needs_persist_rollback(backup: _PersistBackupState) -> bool:
    return bool(
        backup.parquet_backups
        or backup.created_bridge_ids
        or backup.created_tombstone_ids
        or backup.drift_telemetry_persisted
        or backup.inmem_cl_snap
    )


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
) -> None:
    backup.drift_model_version = model_version
    backup.prev_drift_telemetry = prev_drift_telemetry
    backup.created_tombstone_ids, backup.drift_telemetry_persisted = _persist_tombstones_and_drift_atomic(
        store, tombstones, drift_telemetry, batch_id=job_id or f"inc_{backup.tok}", model_version=model_version
    )
    if telemetry_out is not None:
        telemetry_out["tombstones"] = [
            {"old_cluster_id": o, "new_cluster_id": n, "event_type": e} for o, n, e in tombstones
        ]
        if drift_telemetry is not None:
            telemetry_out["drift_telemetry"] = drift_telemetry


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
) -> None:
    from . import incremental as _inc_mod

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
        n_base_records = _count_relation_rows(
            con, "_fused_inc_base" if _table_exists(con, "_fused_inc_base") else clusters_table
        )
        backup = _PersistBackupState()
        if should_persist_cl:
            _snapshot_inmem_clusters_before_persist(con, store, clusters_table, model_version, backup)
        try:
            tombstones: list[tuple[str, str | None, str]] = []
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
                )
            n_curr_records = (
                _count_relation_rows(con, clusters_table) if _table_exists(con, clusters_table) else n_base_records
            )
            drift_telemetry, prev_drift = (
                _compute_drift_telemetry(
                    con,
                    store,
                    existing_edges_table,
                    model_version,
                    n_base_records=n_base_records,
                    n_curr_records=n_curr_records,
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
            )
            if on_commit is not None:
                on_commit()
        except Exception:
            if _needs_persist_rollback(backup):
                _rollback_persist_backup_state(con, store, clusters_table, update_active=update_active, backup=backup)
            raise
        finally:
            _cleanup_persist_backup_state(con, backup)
