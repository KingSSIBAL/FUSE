"""Bounded k-Truss hairball cascade and MaxST bottleneck confidence diagnostics for touched incremental clusters."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import (
    _clusters_uid_sql,
    _normalize_uid_col_sql,
    _qualify_uid_sql,
    _table_exists,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    import duckdb

MAX_KTRUSS_NODES: int = 2_000
MAX_KTRUSS_EDGES: int = 20_000
_DEFAULT_HAIRBALL_NODE_LIMIT = 500
_DEFAULT_HAIRBALL_EDGE_LIMIT = 5_000


def _nonempty_rel(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    if not _table_exists(con, name):
        return False
    row = con.execute(f"SELECT 1 FROM {su.escape_identifier(name)} LIMIT 1").fetchone()  # noqa: S608
    return row is not None


def _sigmoid_sql(mw_expr: str) -> str:
    return f"1.0 / (1.0 + POW(2.0, -LEAST(1000.0, GREATEST(-1000.0, {mw_expr}))))"


def _preferred_uid_from_cfg(cfg: Mapping[str, Any] | None) -> str | None:
    if not isinstance(cfg, Mapping):
        return None
    uids = {
        u.strip()
        for s in (cfg.get("sources") or ())
        if isinstance(s, Mapping) and isinstance(u := s.get("unique_id_col"), str) and u.strip()
    }
    if len(uids) == 1:
        return next(iter(uids))
    top = cfg.get("unique_id_column_name")
    return top.strip() if isinstance(top, str) and top.strip() else None


def _resolve_hairball_cutoff(
    cfg: Mapping[str, Any] | None = None, metrics_json: Mapping[str, Any] | None = None, override: int | None = None
) -> int:
    cands: list[Any] = [override]
    if isinstance(metrics_json, Mapping):
        cands.append(metrics_json.get("hairball_node_cutoff"))
        if isinstance(cm := metrics_json.get("cluster_metrics"), Mapping):
            cands.append(cm.get("hairball_node_cutoff"))
    if isinstance(cfg, Mapping):
        cands.append(cfg.get("hairball_node_cutoff"))
    for raw in cands:
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
            return raw
    return _DEFAULT_HAIRBALL_NODE_LIMIT


def _existing_edge_weight_sql(col_low: AbstractSet[str], threshold_weight: float) -> tuple[str, str] | None:
    has_mw, has_mp = "match_weight" in col_low, "match_probability" in col_low
    if has_mw:
        mw_val = "TRY_CAST(e.match_weight AS DOUBLE)"
        sig_mw = _sigmoid_sql(mw_val)
        mp_sel = (
            f"CASE WHEN e.match_probability IS NOT NULL AND isfinite(TRY_CAST(e.match_probability AS DOUBLE)) "
            f"THEN LEAST(1.0, GREATEST(0.0, TRY_CAST(e.match_probability AS DOUBLE))) ELSE {sig_mw} END"
            if has_mp
            else sig_mw
        )
        return mp_sel, f"e.match_weight IS NOT NULL AND isfinite({mw_val}) AND {mw_val} >= {float(threshold_weight)}"
    if float(threshold_weight) > 0.0:
        return None
    mp_sel = (
        "CASE WHEN e.match_probability IS NOT NULL AND isfinite(TRY_CAST(e.match_probability AS DOUBLE)) "
        "THEN LEAST(1.0, GREATEST(0.0, TRY_CAST(e.match_probability AS DOUBLE))) ELSE 0.5::DOUBLE END"
        if has_mp
        else "0.5::DOUBLE"
    )
    return mp_sel, "TRUE"


def _existing_edge_uid_sql(
    col_low: AbstractSet[str], q_el: str, q_er: str, source_canon_map: Mapping[str, str] | None, *, is_ms: bool
) -> tuple[str, str]:
    if is_ms and {"source_dataset_l", "source_dataset_r"} <= col_low:
        return (
            _qualify_uid_sql(f"e.{q_el}", "e.source_dataset_l", source_canon_map, lower_pfx=True, is_ms=True),
            _qualify_uid_sql(f"e.{q_er}", "e.source_dataset_r", source_canon_map, lower_pfx=True, is_ms=True),
        )
    if is_ms or source_canon_map:
        return (
            _normalize_uid_col_sql(f"e.{q_el}", source_canon_map, lower_pfx=True, is_ms=is_ms),
            _normalize_uid_col_sql(f"e.{q_er}", source_canon_map, lower_pfx=True, is_ms=is_ms),
        )
    return f"CAST(e.{q_el} AS VARCHAR)", f"CAST(e.{q_er} AS VARCHAR)"


def _existing_edges_select_sql(
    con: duckdb.DuckDBPyConnection,
    existing_edges_table: str,
    source_canon_map: Mapping[str, str] | None,
    *,
    is_ms: bool,
    threshold_weight: float,
    has_overlay: bool,
    has_rescored: bool,
    preferred_uid: str | None = None,
) -> str | None:
    if not existing_edges_table or not _table_exists(con, existing_edges_table):
        return None
    raw_cols = su.describe_cols(con, existing_edges_table)
    col_low = {c.lower() for c in raw_cols}
    el_col = su.resolve_pair_id_col(raw_cols, "l", preferred_uid=preferred_uid)
    er_col = su.resolve_pair_id_col(raw_cols, "r", preferred_uid=preferred_uid)
    if not el_col or not er_col:
        return None
    wt_parts = _existing_edge_weight_sql(col_low, threshold_weight)
    if wt_parts is None:
        return None
    mp_sel, mw_where = wt_parts
    u_l, u_r = _existing_edge_uid_sql(
        col_low, su.escape_identifier(el_col), su.escape_identifier(er_col), source_canon_map, is_ms=is_ms
    )
    use_cmp = is_ms or bool(source_canon_map)
    clauses = [mw_where]
    if has_rescored:
        r_col = (
            _normalize_uid_col_sql("r.qual_uid", source_canon_map, lower_pfx=True, is_ms=is_ms)
            if use_cmp
            else "r.bare_uid"
        )
        clauses.append(f"NOT EXISTS (SELECT 1 FROM _fused_inc_rescored_uids r WHERE {u_l} = {r_col})")  # noqa: S608
        clauses.append(f"NOT EXISTS (SELECT 1 FROM _fused_inc_rescored_uids r WHERE {u_r} = {r_col})")  # noqa: S608
    if has_overlay:
        o_l = (
            _normalize_uid_col_sql("o.qual_uid_l", source_canon_map, lower_pfx=True, is_ms=is_ms)
            if use_cmp
            else "CAST(o.unique_id_l AS VARCHAR)"
        )
        o_r = (
            _normalize_uid_col_sql("o.qual_uid_r", source_canon_map, lower_pfx=True, is_ms=is_ms)
            if use_cmp
            else "CAST(o.unique_id_r AS VARCHAR)"
        )
        clauses.append(
            f"NOT EXISTS (SELECT 1 FROM _fused_inc_edges_overlay o "  # noqa: S608
            f"WHERE LEAST({u_l}, {u_r}) = LEAST({o_l}, {o_r}) AND GREATEST({u_l}, {u_r}) = GREATEST({o_l}, {o_r}))"
        )
    q_tbl = su.escape_identifier(existing_edges_table)
    return f"SELECT {u_l} AS uid_l, {u_r} AS uid_r, {mp_sel}::DOUBLE AS match_probability FROM {q_tbl} e WHERE {' AND '.join(clauses)}"  # noqa: S608


def _overlay_edges_select_sql(
    source_canon_map: Mapping[str, str] | None, *, is_ms: bool, threshold_weight: float
) -> str:
    use_cmp = is_ms or bool(source_canon_map)
    u_l = (
        _normalize_uid_col_sql("o.qual_uid_l", source_canon_map, lower_pfx=True, is_ms=is_ms)
        if use_cmp
        else "CAST(o.unique_id_l AS VARCHAR)"
    )
    u_r = (
        _normalize_uid_col_sql("o.qual_uid_r", source_canon_map, lower_pfx=True, is_ms=is_ms)
        if use_cmp
        else "CAST(o.unique_id_r AS VARCHAR)"
    )
    mw_val = "TRY_CAST(o.match_weight AS DOUBLE)"
    mp_sel = (
        f"CASE WHEN o.match_probability IS NOT NULL AND isfinite(TRY_CAST(o.match_probability AS DOUBLE)) "
        f"THEN LEAST(1.0, GREATEST(0.0, TRY_CAST(o.match_probability AS DOUBLE))) ELSE {_sigmoid_sql(mw_val)} END"
    )
    return (
        f"SELECT {u_l} AS uid_l, {u_r} AS uid_r, {mp_sel}::DOUBLE AS match_probability "  # noqa: S608
        f"FROM _fused_inc_edges_overlay o WHERE o.match_weight IS NOT NULL AND isfinite({mw_val}) AND {mw_val} >= {float(threshold_weight)}"
    )


def _resolve_topology_edges_sql(
    con: duckdb.DuckDBPyConnection,
    existing_edges_table: str,
    source_canon_map: Mapping[str, str] | None,
    *,
    is_ms: bool,
    threshold_weight: float,
    preferred_uid: str | None = None,
) -> str | None:
    has_overlay = _nonempty_rel(con, "_fused_inc_edges_overlay")
    has_rescored = _nonempty_rel(con, "_fused_inc_rescored_uids")
    parts: list[str] = []
    if ex_sql := _existing_edges_select_sql(
        con,
        existing_edges_table,
        source_canon_map,
        is_ms=is_ms,
        threshold_weight=threshold_weight,
        has_overlay=has_overlay,
        has_rescored=has_rescored,
        preferred_uid=preferred_uid,
    ):
        parts.append(ex_sql)
    if has_overlay:
        parts.append(_overlay_edges_select_sql(source_canon_map, is_ms=is_ms, threshold_weight=threshold_weight))
    return " UNION ALL ".join(parts) if parts else None


def _format_topology_entry(
    cid: str, size: int, n_edges: int, *, is_oversized: bool, is_ktruss: bool, conf: float | None
) -> dict[str, Any]:
    dens = 1.0 if size <= 1 else round(min(1.0, max(0.0, (2.0 * float(n_edges)) / float(size * (size - 1)))), 4)
    return {
        "cluster_id": cid,
        "size": int(size),
        "n_edges": int(n_edges),
        "density": dens,
        "is_oversized_hairball": bool(is_oversized),
        "is_ktruss_hairball": bool(is_ktruss),
        "maxst_bottleneck_confidence": conf,
    }


def _summarize_topology_entries(topo_by_cid: Mapping[str, Mapping[str, Any]]) -> tuple[int, float | None]:
    ktruss_count = sum(1 for item in topo_by_cid.values() if bool(item.get("is_ktruss_hairball")))
    multi_confs = [
        float(item["maxst_bottleneck_confidence"])
        for item in topo_by_cid.values()
        if int(item.get("size") or 0) >= 2 and item.get("maxst_bottleneck_confidence") is not None
    ]
    return ktruss_count, (min(multi_confs) if multi_confs else None)


def _format_suspicious_topology_item(
    entry: Mapping[str, Any], *, hb_limit: int, hb_edge_limit: int
) -> dict[str, Any] | None:
    sz = int(entry.get("size") or 0)
    raw_dens = entry.get("density")
    dens = float(raw_dens) if isinstance(raw_dens, (int, float)) and not isinstance(raw_dens, bool) else 1.0
    is_hb = bool(entry.get("is_oversized_hairball"))
    is_khb = bool(entry.get("is_ktruss_hairball"))
    if not (is_hb or is_khb or (dens < 0.5 and sz >= 3) or sz > 20):
        return None
    checks = (
        (is_hb, f"Oversized hairball (> {hb_limit} nodes or > {hb_edge_limit} edges)"),
        (is_khb and not is_hb, "k-Truss/Fiedler hairball structure detected"),
        (dens < 0.5 and sz >= 3, "Low internal density"),
        (sz > 20, "Large cluster size"),
    )
    return {
        "cluster_id": str(entry["cluster_id"]),
        "size": sz,
        "density": round(dens, 4),
        "reason": "; ".join(r for cond, r in checks if cond),
        "bridge_edges": [],
        "is_oversized_hairball": is_hb,
        "is_ktruss_hairball": is_khb,
        "maxst_bottleneck_confidence": entry.get("maxst_bottleneck_confidence"),
    }


def _build_touched_edges_cte(q_cl_tbl: str, uid_cmp_sql: str, edges_sql: str) -> str:
    return (
        f"WITH touched_members AS ("  # noqa: S608
        f"SELECT DISTINCT CAST(c.cluster_id AS VARCHAR) AS cid, {uid_cmp_sql} AS uid "
        f"FROM {q_cl_tbl} c WHERE CAST(c.cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))), "
        f"raw_edges AS ({edges_sql}), "
        f"dedup_edges AS ("
        f"SELECT m1.cid, LEAST(r.uid_l, r.uid_r) AS u_l, GREATEST(r.uid_l, r.uid_r) AS u_r, "
        f"MAX(r.match_probability)::DOUBLE AS match_probability "
        f"FROM raw_edges r JOIN touched_members m1 ON r.uid_l = m1.uid "
        f"JOIN touched_members m2 ON r.uid_r = m2.uid AND m1.cid = m2.cid "
        f"WHERE r.uid_l != r.uid_r GROUP BY 1, 2, 3) "
    )


def _fetch_bounded_touched_edges(
    con: duckdb.DuckDBPyConnection, cte: str, fetch_cids: list[str]
) -> dict[str, list[tuple[str, str, float]]]:
    edges_by_cid: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    if not fetch_cids:
        return edges_by_cid
    rows = con.execute(f"{cte}SELECT cid, u_l, u_r, match_probability FROM dedup_edges", [fetch_cids]).fetchall()  # noqa: S608
    for cid_r, ul, ur, mp in rows:
        edges_by_cid[str(cid_r)].append((str(ul), str(ur), float(mp) if mp is not None else 0.0))
    return edges_by_cid


def _evaluate_eligible_clusters(
    con: duckdb.DuckDBPyConnection,
    q_cl_tbl: str,
    uid_cmp_sql: str,
    elig_sizes: Mapping[str, int],
    edges_sql: str | None,
    *,
    hb_limit: int,
    hb_edge_limit: int,
    max_vertices: int,
    max_edges: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if edges_sql is None:
        for cid, sz in elig_sizes.items():
            out[cid] = _format_topology_entry(cid, sz, 0, is_oversized=(sz > hb_limit), is_ktruss=(sz >= 4), conf=0.0)
        return out
    cte = _build_touched_edges_cte(q_cl_tbl, uid_cmp_sql, edges_sql)
    cnt_rows = con.execute(
        f"{cte}SELECT cid, COUNT(*)::BIGINT FROM dedup_edges GROUP BY cid",  # noqa: S608
        [list(elig_sizes)],
    ).fetchall()
    edge_counts = {str(cid_r): int(cnt or 0) for cid_r, cnt in cnt_rows}
    fetch_cids: list[str] = []
    for cid, sz in elig_sizes.items():
        ec = edge_counts.get(cid, 0)
        if ec > max_edges:
            out[cid] = _format_topology_entry(cid, sz, ec, is_oversized=True, is_ktruss=True, conf=0.0)
        elif ec == 0:
            out[cid] = _format_topology_entry(cid, sz, 0, is_oversized=(sz > hb_limit), is_ktruss=(sz >= 4), conf=0.0)
        else:
            fetch_cids.append(cid)
    edges_by_cid = _fetch_bounded_touched_edges(con, cte, fetch_cids)
    if fetch_cids:
        from fused_engine.cluster.correlation import topology as corr_topo

        for cid in fetch_cids:
            sz, ec = elig_sizes[cid], edge_counts[cid]
            is_khb, conf = corr_topo.compute_cluster_topology_diagnostics(
                sz, edges_by_cid.get(cid, []), max_vertices=max_vertices, max_edges=max_edges, seed=seed
            )
            out[cid] = _format_topology_entry(
                cid, sz, ec, is_oversized=(sz > hb_limit or ec > hb_edge_limit), is_ktruss=is_khb, conf=conf
            )
    return out


def compute_incremental_cluster_topology(
    con: duckdb.DuckDBPyConnection,
    clusters_table: str,
    touched_cluster_ids: Sequence[str] | AbstractSet[str],
    *,
    existing_edges_table: str = "scored_pairs",
    is_ms: bool = False,
    source_canon_map: Mapping[str, str] | None = None,
    threshold_weight: float = 0.0,
    hairball_node_cutoff: int = _DEFAULT_HAIRBALL_NODE_LIMIT,
    max_vertices: int = MAX_KTRUSS_NODES,
    max_edges: int = MAX_KTRUSS_EDGES,
    seed: int = 42,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute bounded k-Truss hairball & MaxST bottleneck diagnostics for touched incremental clusters."""
    if isinstance(threshold_weight, bool) or not math.isfinite(float(threshold_weight)):
        raise ValueError(f"threshold_weight must be finite, got {threshold_weight!r}")
    if isinstance(max_vertices, bool) or isinstance(max_edges, bool) or max_vertices < 1 or max_edges < 1:
        raise ValueError("max_vertices and max_edges must be integers >= 1")
    cids = sorted({s for c in touched_cluster_ids if (s := str(c))})
    if not cids or not _table_exists(con, clusters_table):
        return {}
    hb_limit = max(1, int(hairball_node_cutoff))
    hb_edge_limit = max(_DEFAULT_HAIRBALL_EDGE_LIMIT, hb_limit * 10)
    cl_cols_map = {c.lower(): c for c in su.describe_cols(con, clusters_table)}
    uid_col = cl_cols_map.get("unique_id") or cl_cols_map.get("id") or "unique_id"
    use_cmp = is_ms or bool(source_canon_map)
    cl_cols_eff = set(cl_cols_map) if is_ms else (set(cl_cols_map) - {"source_dataset"})
    uid_cmp_sql = _clusters_uid_sql(
        cl_cols_eff, alias="c", is_ms=is_ms, source_canon_map=source_canon_map, lower_pfx=use_cmp, uid_col=uid_col
    )
    q_cl_tbl = su.escape_identifier(clusters_table)
    size_rows = con.execute(
        f"SELECT CAST(c.cluster_id AS VARCHAR) AS cid, COUNT(DISTINCT {uid_cmp_sql})::BIGINT AS sz "  # noqa: S608
        f"FROM {q_cl_tbl} c WHERE CAST(c.cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) GROUP BY 1",
        [cids],
    ).fetchall()
    out: dict[str, dict[str, Any]] = {}
    elig_sizes: dict[str, int] = {}
    for raw_cid, raw_sz in size_rows:
        cid, sz = str(raw_cid), int(raw_sz or 0)
        if sz <= 1:
            out[cid] = _format_topology_entry(cid, sz, 0, is_oversized=False, is_ktruss=False, conf=1.0)
        elif sz > max_vertices:
            out[cid] = _format_topology_entry(cid, sz, 0, is_oversized=True, is_ktruss=True, conf=0.0)
        else:
            elig_sizes[cid] = sz
    if elig_sizes:
        edges_sql = _resolve_topology_edges_sql(
            con,
            existing_edges_table,
            source_canon_map,
            is_ms=is_ms,
            threshold_weight=threshold_weight,
            preferred_uid=_preferred_uid_from_cfg(cfg),
        )
        out.update(
            _evaluate_eligible_clusters(
                con,
                q_cl_tbl,
                uid_cmp_sql,
                elig_sizes,
                edges_sql,
                hb_limit=hb_limit,
                hb_edge_limit=hb_edge_limit,
                max_vertices=max_vertices,
                max_edges=max_edges,
                seed=seed,
            )
        )
    return dict(sorted(out.items()))
