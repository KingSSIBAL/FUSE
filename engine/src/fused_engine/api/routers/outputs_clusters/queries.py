"""DuckDB cluster summary, edge window, and topology query helpers."""

from __future__ import annotations

import contextlib
import math
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine.api.deps import find_scored_source
from fused_engine.api.routers.outputs_export import _resolve_model_and_clusters_table
from fused_engine.cluster.correlation import MAX_KTRUSS_EDGES, MAX_KTRUSS_NODES, compute_cluster_topology_diagnostics
from fused_engine.cluster.incremental import _clusters_uid_sql
from fused_engine.sqlutil import (
    canonical_source_name,
    describe_cols,
    escape_identifier,
    finite_float,
    match_weight_to_probability,
    resolve_pair_id_col,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.store import ProjectStore


def _resolve_clusters_context(
    con: DuckCon, store: ProjectStore, model_version: str | None = None
) -> tuple[str | None, float, str | None, dict[str, Any], int]:
    cfg = store.read_config()
    found_ver, threshold, tbl, clean_req, hb_cutoff = _resolve_model_and_clusters_table(con, store, cfg, model_version)
    eff_ver = found_ver or clean_req
    return tbl, threshold, find_scored_source(store, eff_ver, fallback_any=clean_req is None), cfg, hb_cutoff


def _build_scored_clusters_query(
    q_tbl: str,
    q_c_uid: str,
    m_uid: str,
    weights_cte: str,
    *,
    hb_cutoff: int,
    threshold: float,
    limit: int,
    offset: int,
    min_density: float | None,
) -> tuple[str, list[float]]:
    hb_edge_cutoff = max(5000, hb_cutoff * 10)
    filter_density = min_density is not None and min_density > 0.0
    cte_limit = "" if filter_density else f" ORDER BY size DESC, cluster_id LIMIT {int(limit)} OFFSET {int(offset)}"
    density_expr = "CASE WHEN tc.size <= 1 THEN 1.0::DOUBLE ELSE LEAST(1.0::DOUBLE, (2.0 * COALESCE(ec.edge_cnt, 0.0)) / (tc.size::DOUBLE * (tc.size - 1)::DOUBLE)) END"
    base_ctes = (
        f"WITH top_clusters AS (SELECT CAST(cluster_id AS VARCHAR) AS cluster_id, COUNT(*)::INT AS size, CAST(MIN({q_c_uid}) AS VARCHAR) AS canonical_label FROM {q_tbl} GROUP BY cluster_id{cte_limit}), "  # noqa: S608
        f"members AS (SELECT CAST(c.cluster_id AS VARCHAR) AS cluster_id, {m_uid} AS uid FROM {q_tbl} c JOIN top_clusters tc ON CAST(c.cluster_id AS VARCHAR) = tc.cluster_id WHERE tc.size > 1), "
        f"{weights_cte}"
    )
    select_body = (
        f"SELECT tc.cluster_id, tc.size, {density_expr} AS density, "  # noqa: S608
        f"(tc.size > {hb_cutoff} OR COALESCE(ec.edge_cnt, 0) > {hb_edge_cutoff}) AS is_oversized_hairball, "
        f"tc.canonical_label, ec.min_weight, ec.max_weight, ec.mean_weight "
        f"FROM top_clusters tc LEFT JOIN edge_counts ec ON tc.cluster_id = ec.cluster_id"
    )
    if min_density is not None and min_density > 0.0:
        sql = f"{base_ctes}, scored_clusters AS ({select_body}) SELECT cluster_id, size, density, is_oversized_hairball, canonical_label, min_weight, max_weight, mean_weight FROM scored_clusters WHERE density >= ? ORDER BY size DESC, cluster_id LIMIT {int(limit)} OFFSET {int(offset)}"  # noqa: S608
        return sql, [threshold, float(min_density)]
    return f"{base_ctes} {select_body} ORDER BY tc.size DESC, tc.cluster_id", [threshold]


def _finite_mw_sql(expr: str) -> str:
    return f"CASE WHEN {expr} IS NULL THEN 0.0 WHEN isfinite(CAST({expr} AS DOUBLE)) THEN CAST({expr} AS DOUBLE) ELSE NULL END"


def _page_edge_prob_sql(p_cols: Sequence[str]) -> tuple[str | None, str]:
    col_low = {c.lower(): c for c in p_cols}
    mw_col, mp_col = col_low.get("match_weight"), col_low.get("match_probability")
    mp_fin = (
        f"CASE WHEN isfinite(CAST(s.{escape_identifier(mp_col)} AS DOUBLE)) "
        f"THEN LEAST(1.0, GREATEST(0.0, CAST(s.{escape_identifier(mp_col)} AS DOUBLE))) ELSE NULL END"
        if mp_col
        else None
    )
    mw_fin = (
        f"CASE WHEN isfinite(CAST(s.{escape_identifier(mw_col)} AS DOUBLE)) "
        f"THEN 1.0 / (1.0 + POW(2.0, -LEAST(60.0, GREATEST(-60.0, CAST(s.{escape_identifier(mw_col)} AS DOUBLE))))) ELSE NULL END"
        if mw_col
        else None
    )
    if mp_fin and mw_fin:
        return mw_col, f"COALESCE({mp_fin}, {mw_fin}, 0.5::DOUBLE)"
    if mp_fin:
        return None, f"COALESCE({mp_fin}, 0.5::DOUBLE)"
    if mw_fin:
        return mw_col, f"COALESCE({mw_fin}, 0.5::DOUBLE)"
    return None, "1.0::DOUBLE"


def _classify_page_topology_rows(rows: list[dict[str, Any]]) -> dict[str, int]:
    elig_sizes: dict[str, int] = {}
    for r in rows:
        sz = int(r.get("size") or 0)
        if sz <= 1:
            r["is_ktruss_hairball"], r["maxst_bottleneck_confidence"] = False, 1.0
        elif bool(r.get("is_oversized_hairball")) or sz > MAX_KTRUSS_NODES:
            r["is_ktruss_hairball"], r["maxst_bottleneck_confidence"] = True, 0.0
        else:
            elig_sizes[str(r["cluster_id"])] = sz
    return elig_sizes


def _page_edge_sql_parts(
    q_tbl: str, m_uid: str, sp_info: tuple[list[str], str, str, str]
) -> tuple[str | None, str, str, str]:
    p_cols, sp_ref, sp_l, sp_r = sp_info
    mw_col, mp_sql = _page_edge_prob_sql(p_cols)
    mw_where = f"{_finite_mw_sql(f's.{escape_identifier(mw_col)}')} >= ? AND " if mw_col else ""
    cte = (
        f"WITH page_members AS (SELECT CAST(c.cluster_id AS VARCHAR) AS cid, {m_uid} AS uid "  # noqa: S608
        f"FROM {q_tbl} c WHERE CAST(c.cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))) "
    )
    from_where = (
        f"FROM {sp_ref} s JOIN page_members m1 ON {sp_l} = m1.uid "
        f"JOIN page_members m2 ON {sp_r} = m2.uid AND m1.cid = m2.cid "
        f"WHERE {mw_where}{sp_l} != {sp_r}"
    )
    return mw_col, mp_sql, cte, from_where


def _count_page_cluster_edges(
    con: DuckCon, cte: str, from_where: str, cids: list[str], mw_col: str | None, threshold: float
) -> dict[str, int]:
    params: list[Any] = [cids, threshold] if mw_col else [cids]
    q = f"{cte}SELECT m1.cid, COUNT(*)::BIGINT {from_where} GROUP BY m1.cid"
    return {str(cid_r): int(cnt) for cid_r, cnt in con.execute(q, params).fetchall()}


def _partition_bounded_page_cids(
    elig_sizes: Mapping[str, int], edge_counts: Mapping[str, int]
) -> tuple[set[str], list[str]]:
    oversized: set[str] = set()
    fetchable: list[str] = []
    for cid in elig_sizes:
        if (cnt := edge_counts.get(cid)) is None:
            continue
        if cnt > MAX_KTRUSS_EDGES:
            oversized.add(cid)
        else:
            fetchable.append(cid)
    return oversized, fetchable


def _fetch_bounded_page_edges(
    con: DuckCon,
    cte: str,
    from_where: str,
    sp_l: str,
    sp_r: str,
    mp_sql: str,
    fetch_cids: list[str],
    mw_col: str | None,
    threshold: float,
) -> dict[str, list[tuple[str, str, float]]]:
    edges_by_cid: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    if not fetch_cids:
        return edges_by_cid
    q = f"{cte}SELECT m1.cid, CAST({sp_l} AS VARCHAR), CAST({sp_r} AS VARCHAR), {mp_sql}::DOUBLE {from_where}"
    params: list[Any] = [fetch_cids, threshold] if mw_col else [fetch_cids]
    for cid_r, ul, ur, mp in con.execute(q, params).fetchall():
        edges_by_cid[str(cid_r)].append((str(ul), str(ur), float(mp)))
    return edges_by_cid


def _enrich_page_cluster_topology(
    con: DuckCon,
    rows: list[dict[str, Any]],
    q_tbl: str,
    m_uid: str,
    sp_info: tuple[list[str], str, str, str],
    threshold: float,
    *,
    seed: int = 42,
) -> None:
    elig_sizes = _classify_page_topology_rows(rows)
    if not elig_sizes:
        return
    _, _, sp_l, sp_r = sp_info
    mw_col, mp_sql, cte, from_where = _page_edge_sql_parts(q_tbl, m_uid, sp_info)
    edge_counts = _count_page_cluster_edges(con, cte, from_where, list(elig_sizes), mw_col, threshold)
    oversized_cids, fetch_cids = _partition_bounded_page_cids(elig_sizes, edge_counts)
    edges_by_cid = _fetch_bounded_page_edges(con, cte, from_where, sp_l, sp_r, mp_sql, fetch_cids, mw_col, threshold)
    for r in rows:
        cid = str(r["cluster_id"])
        if cid in oversized_cids:
            r["is_ktruss_hairball"], r["maxst_bottleneck_confidence"] = True, 0.0
        elif cid in elig_sizes:
            r["is_ktruss_hairball"], r["maxst_bottleneck_confidence"] = compute_cluster_topology_diagnostics(
                elig_sizes[cid], edges_by_cid.get(cid, []), seed=seed
            )


def _cluster_edge_tie_sql(p_cols: Sequence[str], preferred_uid: str | None) -> str:
    p_lmap = {c.lower(): c for c in p_cols}
    id_l_col = resolve_pair_id_col(p_cols, "l", preferred_uid=preferred_uid)
    id_r_col = resolve_pair_id_col(p_cols, "r", preferred_uid=preferred_uid)
    tie_parts = [
        f"{escape_identifier(col)} ASC NULLS FIRST"
        for col in (id_l_col, id_r_col, p_lmap.get("source_dataset_l"), p_lmap.get("source_dataset_r"))
        if col is not None
    ]
    return ", ".join(tie_parts)


def _build_cluster_edges_cte(
    con: DuckCon,
    tbl: str,
    cluster_id: str,
    c_uid_col: str,
    *,
    use_comp: bool,
    src_canon_map: Mapping[str, str],
    sp_info: tuple[list[str], str, str, str],
    threshold: float,
    preferred_uid: str | None = None,
) -> tuple[str, list[Any], str | None, str, str, str]:
    p_cols, sp_ref, sp_l, sp_r = sp_info
    q_tbl = escape_identifier(tbl)
    m_uid = _clusters_uid_sql(
        {c.lower() for c in describe_cols(con, tbl)},
        alias="c",
        is_ms=use_comp,
        source_canon_map=src_canon_map,
        lower_pfx=True,
        uid_col=c_uid_col,
    )
    s_proj = ", ".join(f"s.{escape_identifier(c)}" for c in p_cols)
    e_proj = ", ".join(escape_identifier(c) for c in p_cols)
    mw_col = next((c for c in p_cols if c.lower() == "match_weight"), None)
    tie_sql = _cluster_edge_tie_sql(p_cols, preferred_uid)
    if mw_col is not None:
        q_mw = escape_identifier(mw_col)
        s_mw_fin = _finite_mw_sql(f"s.{q_mw}")
        e_mw_fin = f"CASE WHEN isfinite(CAST({q_mw} AS DOUBLE)) THEN CAST({q_mw} AS DOUBLE) ELSE NULL END"
        mw_ord = f"{s_mw_fin} DESC NULLS LAST, "
        mw_where = f"{s_mw_fin} >= ? AND "
        params: list[Any] = [cluster_id, threshold]
        win_sql = f"COUNT(*) OVER ()::INT AS __fuse_cnt, ROUND(MIN({e_mw_fin}) OVER (), 4) AS __fuse_min_w, ROUND(MAX({e_mw_fin}) OVER (), 4) AS __fuse_max_w, ROUND(AVG({e_mw_fin}) OVER (), 4) AS __fuse_mean_w"
        ord_cols = f"COALESCE({e_mw_fin}, 0.0) ASC" + (f", {tie_sql}" if tie_sql else "")
        ord_sql = f" ORDER BY {ord_cols}"
    else:
        mw_ord, mw_where, params = "", "", [cluster_id]
        win_sql = "COUNT(*) OVER ()::INT AS __fuse_cnt, NULL::DOUBLE AS __fuse_min_w, NULL::DOUBLE AS __fuse_max_w, NULL::DOUBLE AS __fuse_mean_w"
        ord_sql = f" ORDER BY {tie_sql}" if tie_sql else ""
    cte_sql = (
        f"WITH uid_set AS (SELECT DISTINCT {m_uid} AS uid FROM {q_tbl} c WHERE CAST(c.cluster_id AS VARCHAR) = ?), "  # noqa: S608
        f"cluster_edges AS (SELECT {s_proj} FROM {sp_ref} s JOIN uid_set u1 ON {sp_l} = u1.uid JOIN uid_set u2 ON {sp_r} = u2.uid "
        f"WHERE {mw_where}{sp_l} != {sp_r} "
        f"QUALIFY ROW_NUMBER() OVER (PARTITION BY LEAST({sp_l}, {sp_r}), GREATEST({sp_l}, {sp_r}) ORDER BY {mw_ord}{sp_l} ASC, {sp_r} ASC) = 1) "
    )
    return cte_sql, params, mw_col, e_proj, win_sql, ord_sql


def _query_cluster_edges_and_stats(
    con: DuckCon,
    tbl: str,
    cluster_id: str,
    c_uid_col: str,
    *,
    use_comp: bool,
    src_canon_map: Mapping[str, str],
    sp_info: tuple[list[str], str, str, str] | None,
    threshold: float,
    preferred_uid: str | None = None,
) -> tuple[list[dict[str, Any]], int, bool, float | None, float | None, float | None]:
    if sp_info is None:
        return [], 0, False, None, None, None
    p_cols = sp_info[0]
    cte_sql, params, _, e_proj, win_sql, ord_sql = _build_cluster_edges_cte(
        con,
        tbl,
        cluster_id,
        c_uid_col,
        use_comp=use_comp,
        src_canon_map=src_canon_map,
        sp_info=sp_info,
        threshold=threshold,
        preferred_uid=preferred_uid,
    )
    arrow_tbl = con.execute(
        f"{cte_sql}SELECT {e_proj}, {win_sql} FROM cluster_edges{ord_sql} LIMIT 1000",  # noqa: S608
        params,
    ).to_arrow_table()
    if arrow_tbl.num_rows == 0:
        return [], 0, False, None, None, None
    n_p = len(p_cols)
    total_edges = int(arrow_tbl.column(n_p)[0].as_py() or 0)
    min_raw, max_raw, mean_raw = (arrow_tbl.column(n_p + i)[0].as_py() for i in (1, 2, 3))
    min_w = float(min_raw) if min_raw is not None and math.isfinite(float(min_raw)) else None
    max_w = float(max_raw) if max_raw is not None and math.isfinite(float(max_raw)) else None
    mean_w = float(mean_raw) if mean_raw is not None and math.isfinite(float(mean_raw)) else None
    edges = pa.Table.from_arrays(arrow_tbl.columns[:n_p], schema=pa.schema(list(arrow_tbl.schema)[:n_p])).to_pylist()
    return edges, total_edges, total_edges > 1000, min_w, max_w, mean_w


def _query_cluster_topology_edges(
    con: DuckCon,
    tbl: str,
    cluster_id: str,
    c_uid_col: str,
    *,
    use_comp: bool,
    src_canon_map: Mapping[str, str],
    sp_info: tuple[list[str], str, str, str],
    threshold: float,
) -> list[tuple[str, str, float]]:
    p_cols, sp_ref, sp_l, sp_r = sp_info
    q_tbl = escape_identifier(tbl)
    m_uid = _clusters_uid_sql(
        {c.lower() for c in describe_cols(con, tbl)},
        alias="c",
        is_ms=use_comp,
        source_canon_map=src_canon_map,
        lower_pfx=True,
        uid_col=c_uid_col,
    )
    mw_col, mp_sql = _page_edge_prob_sql(p_cols)
    mw_ord = f"{_finite_mw_sql(f's.{escape_identifier(mw_col)}')} DESC NULLS LAST, " if mw_col else ""
    mw_where = f"{_finite_mw_sql(f's.{escape_identifier(mw_col)}')} >= ? AND " if mw_col else ""
    params: list[Any] = [cluster_id, threshold] if mw_col else [cluster_id]
    q = (
        f"WITH uid_set AS (SELECT DISTINCT {m_uid} AS uid FROM {q_tbl} c WHERE CAST(c.cluster_id AS VARCHAR) = ?) "  # noqa: S608
        f"SELECT CAST({sp_l} AS VARCHAR), CAST({sp_r} AS VARCHAR), {mp_sql}::DOUBLE "
        f"FROM {sp_ref} s JOIN uid_set u1 ON {sp_l} = u1.uid JOIN uid_set u2 ON {sp_r} = u2.uid "
        f"WHERE {mw_where}{sp_l} != {sp_r} "
        f"QUALIFY ROW_NUMBER() OVER (PARTITION BY LEAST({sp_l}, {sp_r}), GREATEST({sp_l}, {sp_r}) ORDER BY {mw_ord}{sp_l} ASC, {sp_r} ASC) = 1"
    )
    return [
        (str(ul), str(ur), float(mp) if mp is not None else 0.0) for ul, ur, mp in con.execute(q, params).fetchall()
    ]


def _detail_edge_prob(edge: Mapping[str, Any]) -> float:
    with contextlib.suppress(ValueError):
        return min(1.0, max(0.0, finite_float(edge.get("match_probability"))))
    with contextlib.suppress(ValueError):
        return match_weight_to_probability(finite_float(edge.get("match_weight")), clamp=60.0)
    return 0.0


def _canon_detail_src(raw_src: str, src_canon_map: Mapping[str, str] | None) -> str:
    canon = canonical_source_name(raw_src)
    if src_canon_map:
        canon = src_canon_map.get(canon.lower(), canon)
    return canon.lower()


def _qualify_detail_endpoint(
    edge: Mapping[str, Any], side: str, *, uid_col: str | None = None, src_canon_map: Mapping[str, str] | None = None
) -> str:
    raw_uid = edge.get(uid_col) if uid_col else None
    if raw_uid is None or str(raw_uid) == "":
        raw_uid = edge.get(f"unique_id_{side}") or edge.get(f"join_key_{side}")
    uid = str(raw_uid) if raw_uid is not None else ""
    if not uid:
        return ""
    if ":" in uid:
        pfx, rest = uid.split(":", 1)
        return f"{_canon_detail_src(pfx, src_canon_map)}:{rest}"
    src = str(edge.get(f"source_dataset_{side}") or "").strip()
    return f"{_canon_detail_src(src, src_canon_map)}:{uid}" if src else uid


def _compute_detail_topology(
    total_records: int,
    total_edges: int,
    edges: Sequence[Mapping[str, Any]],
    *,
    topo_edges: Sequence[tuple[str, str, float]] | None = None,
    uid_l_col: str | None = None,
    uid_r_col: str | None = None,
    src_canon_map: Mapping[str, str] | None = None,
    seed: int = 42,
) -> tuple[bool, float | None]:
    if total_records <= 1:
        return False, 1.0
    if total_records > MAX_KTRUSS_NODES or total_edges > MAX_KTRUSS_EDGES:
        return True, 0.0
    if topo_edges is not None:
        return (
            (False, None)
            if not topo_edges
            else compute_cluster_topology_diagnostics(total_records, topo_edges, seed=seed)
        )
    if not edges:
        return False, None
    w_edges: list[tuple[str, str, float]] = []
    for e in edges:
        ul = _qualify_detail_endpoint(e, "l", uid_col=uid_l_col, src_canon_map=src_canon_map)
        ur = _qualify_detail_endpoint(e, "r", uid_col=uid_r_col, src_canon_map=src_canon_map)
        if ul and ur:
            w_edges.append((ul, ur, _detail_edge_prob(e)))
    return compute_cluster_topology_diagnostics(total_records, w_edges, seed=seed)
