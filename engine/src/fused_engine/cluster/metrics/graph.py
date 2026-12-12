"""Cluster graph metrics (density, centrality, bridges, hairball gating, k-truss, and MaxST)."""

from __future__ import annotations

import contextlib
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine import sqlutil as su
from fused_engine.cluster.correlation import _MAX_KTRUSS_EDGES, _MAX_KTRUSS_NODES, compute_cluster_topology_diagnostics
from fused_engine.cluster.incremental import _configured_source_canon_map, _qualify_uid_sql
from fused_engine.splink_layer import cluster as sc

from .truth_resolution import (
    HAIRBALL_EDGE_LIMIT,
    HAIRBALL_NODE_LIMIT,
    GraphMetricsSummary,
    _clusters_fully_source_prefixed,
    _is_explicit_single_dedupe,
    _preferred_pair_uid,
    _strip_pfx_uid_sql,
)

if TYPE_CHECKING:
    import duckdb


def _filter_valid_parquet_iter(paths: Iterable[Path]) -> list[Path]:
    return [f for f in paths if f.is_file() and su.is_valid_parquet(f)]


def _valid_parquet_paths(items: Sequence[Path | str]) -> list[Path]:
    out: list[Path] = []
    for sp in items:
        p = Path(sp).resolve()
        cands = p.glob("**/*.parquet") if p.is_dir() else ([p] if p.is_file() else ())
        out.extend(_filter_valid_parquet_iter(cands))
    return out


def _resolve_edge_source(
    con: duckdb.DuckDBPyConnection,
    scored_dir: Path | Sequence[Path | str] | str | None = None,
    scored_table: str | None = None,
) -> tuple[str | None, list[Path]]:
    cand = (
        scored_table.strip('"')
        if scored_table
        else (
            scored_dir.strip('"')
            if isinstance(scored_dir, str)
            and not scored_dir.endswith(".parquet")
            and "/" not in scored_dir
            and "\\" not in scored_dir
            else None
        )
    )
    if cand and su.table_exists(con, cand):
        return su.project_select_sql(con, cand, is_table=True), []
    items: Sequence[Path | str] = (
        [scored_dir]
        if isinstance(scored_dir, (str, Path))
        else (scored_dir if isinstance(scored_dir, Sequence) else ())
    )
    if p_paths := _valid_parquet_paths(items):
        return su.project_select_sql(
            con, f"read_parquet([{', '.join(su.sql_str(p) for p in p_paths)}], union_by_name=true)", is_table=False
        ), p_paths
    return (
        (su.project_select_sql(con, "scored_pairs", is_table=True), [])
        if su.table_exists(con, "scored_pairs")
        else (None, [])
    )


def _format_suspicious_item(
    cid: Any,
    s: int,
    dens: float,
    is_hb: bool,
    c_br: list[tuple[Any, Any]],
    hb_limit: int,
    hb_edge_limit: int | None = None,
    *,
    is_ktruss_hb: bool = False,
    maxst_conf: float | None = None,
) -> dict[str, Any]:
    ed_lim = hb_edge_limit if hb_edge_limit is not None else max(HAIRBALL_EDGE_LIMIT, hb_limit * 10)
    checks = (
        (is_hb, f"Oversized hairball (> {hb_limit} nodes or > {ed_lim} edges)"),
        (is_ktruss_hb and not is_hb, "k-Truss/Fiedler hairball structure detected"),
        (bool(c_br) and s >= 3, "Critical bridge edge detected"),
        (dens < 0.5 and s >= 3, "Low internal density"),
        (s > 20, "Large cluster size"),
    )
    return {
        "cluster_id": cid,
        "size": s,
        "density": round(dens, 4),
        "reason": "; ".join(r for cond, r in checks if cond),
        "bridge_edges": c_br,
        "is_oversized_hairball": is_hb,
        "is_ktruss_hairball": is_ktruss_hb,
        "maxst_bottleneck_confidence": maxst_conf,
    }


def _compute_ktruss_and_maxst_by_cluster(
    con: duckdb.DuckDBPyConnection, *, seed: int = 42
) -> dict[str, tuple[bool, float]]:
    ms_cols = {c.lower() for c in su.describe_cols(con, "_fused_multi_stats")}
    prob_ord = "min_prob ASC, " if "min_prob" in ms_cols else ""
    meta_rows = con.execute(
        f"SELECT CAST(cluster_id AS VARCHAR), cluster_size, n_edges FROM _fused_multi_stats "  # noqa: S608
        f"ORDER BY (cluster_size > {_MAX_KTRUSS_NODES} OR n_edges > {_MAX_KTRUSS_EDGES}) DESC, "
        "(n_edges < (cluster_size::BIGINT * (cluster_size::BIGINT - 1)) // 2) DESC, "
        f"density ASC, {prob_ord}cluster_size DESC, CAST(cluster_id AS VARCHAR) ASC LIMIT 200"
    ).fetchall()
    if not meta_rows:
        return {}
    topo: dict[str, tuple[bool, float]] = {}
    elig_sizes: dict[str, int] = {}
    for raw_cid, raw_sz, raw_ec in meta_rows:
        cid_s, sz, ec = str(raw_cid), int(raw_sz), int(raw_ec)
        if sz > _MAX_KTRUSS_NODES or ec > _MAX_KTRUSS_EDGES:
            topo[cid_s] = (True, 0.0)
        elif ec > 0:
            elig_sizes[cid_s] = sz
        else:
            topo[cid_s] = (sz >= 4, 0.0)
    if not elig_sizes:
        return topo
    edges_by_cid: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    q = "SELECT CAST(cluster_id AS VARCHAR), CAST(unique_id_l AS VARCHAR), CAST(unique_id_r AS VARCHAR), match_probability FROM _fused_active_edges WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"
    for cid_r, ul, ur, mp in con.execute(q, [list(elig_sizes)]).fetchall():
        edges_by_cid[str(cid_r)].append((str(ul), str(ur), float(mp) if mp is not None else 0.0))
    for cid_s, sz in elig_sizes.items():
        topo[cid_s] = compute_cluster_topology_diagnostics(sz, edges_by_cid.get(cid_s, []), seed=seed)
    return topo


def _build_multi_stats(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_multi_stats AS "
        "WITH ec AS (SELECT cluster_id, COUNT(*)::BIGINT AS n_edges, COALESCE(MIN(match_probability), 0.0)::DOUBLE AS min_prob FROM _fused_active_edges GROUP BY cluster_id) "
        "SELECT s.cluster_id, s.cluster_size, COALESCE(ec.n_edges, 0)::BIGINT AS n_edges, "
        "COALESCE(ec.min_prob, 0.0)::DOUBLE AS min_prob, "
        "CASE WHEN s.cluster_size > 1 "
        "THEN LEAST(1.0, GREATEST(0.0, 2.0 * COALESCE(ec.n_edges, 0)::DOUBLE / (s.cluster_size::DOUBLE * (s.cluster_size::DOUBLE - 1.0)))) "
        "ELSE 1.0 END AS density "
        "FROM _fused_cluster_sizes s LEFT JOIN ec ON s.cluster_id = ec.cluster_id "
        "WHERE s.cluster_size >= 2"
    )


def _prepare_gm_candidates(
    con: duckdb.DuckDBPyConnection, c_ident: str, m_uid: str, min_gm_sz: int, hb_limit: int, *, inc_cent: bool
) -> tuple[bool, dict[Any, float]]:
    hb_edge_limit = max(HAIRBALL_EDGE_LIMIT, hb_limit * 10)
    clique_pred = "cluster_size >= 3 AND n_edges = (cluster_size::BIGINT * (cluster_size::BIGINT - 1)) // 2"
    elig_where = f"cluster_size >= {min_gm_sz} AND cluster_size <= {hb_limit} AND n_edges > 0 AND n_edges <= {hb_edge_limit} AND NOT ({clique_pred})"
    clique_nc: dict[Any, float] = {}
    if inc_cent:
        q_cq = f"SELECT DISTINCT {m_uid} FROM {c_ident} WHERE cluster_id IN (SELECT cluster_id FROM _fused_multi_stats WHERE cluster_size <= {hb_limit} AND n_edges <= {hb_edge_limit} AND {clique_pred})"  # noqa: S608
        clique_nc = {u: 1.0 for (u,) in con.execute(q_cq).fetchall()}
    row = con.execute(f"SELECT COALESCE(SUM(n_edges), 0)::BIGINT FROM _fused_multi_stats WHERE {elig_where}").fetchone()  # noqa: S608
    cand_edges = int(row[0] or 0) if row else 0
    if cand_edges == 0:
        return False, clique_nc
    if cand_edges > int(sc.GM_MAX_NON_CLIQUE_EDGES):
        top_k = max(1, int(sc.GM_TOP_CANDIDATE_CLUSTERS))
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_gm_cands AS SELECT cluster_id FROM _fused_multi_stats WHERE {elig_where} "  # noqa: S608
            f"ORDER BY (cluster_size > 20 OR (density < 0.5 AND cluster_size >= 3)) DESC, cluster_size DESC, density ASC, CAST(cluster_id AS VARCHAR) ASC LIMIT {top_k}"
        )
    else:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_gm_cands AS SELECT cluster_id FROM _fused_multi_stats WHERE {elig_where}"  # noqa: S608
        )
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _fused_multi_clusters AS SELECT DISTINCT {m_uid}, cluster_id FROM {c_ident} WHERE cluster_id IN (SELECT cluster_id FROM _fused_gm_cands); "  # noqa: S608
        "CREATE OR REPLACE TEMP TABLE _fused_active_edges_filtered AS SELECT unique_id_l, unique_id_r, match_weight, match_probability, cluster_id FROM _fused_active_edges WHERE cluster_id IN (SELECT cluster_id FROM _fused_gm_cands);"
    )
    return True, clique_nc


def _query_suspicious_and_density(
    con: duckdb.DuckDBPyConnection,
    bridges: list[tuple[Any, Any]],
    singletons: int,
    total_clusters: int,
    hairball_node_cutoff: int = HAIRBALL_NODE_LIMIT,
    topo_by_cid: Mapping[str, tuple[bool, float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    sum_d, min_d, max_d = con.execute(
        "SELECT COALESCE(SUM(density), 0.0), MIN(density), MAX(density) FROM _fused_multi_stats"
    ).fetchone() or (0.0, None, None)
    min_pool = (
        min(float(min_d), 1.0)
        if (min_d is not None and singletons > 0)
        else (float(min_d) if min_d is not None else 1.0)
    )
    max_pool = (
        max(float(max_d), 1.0)
        if (max_d is not None and singletons > 0)
        else (float(max_d) if max_d is not None else 1.0)
    )
    dens_sum = {
        "mean_density": round((float(sum_d) + float(singletons)) / max(total_clusters, 1), 4),
        "min_density": round(min_pool, 4),
        "max_density": round(max_pool, 4),
    }
    bridges_by_cid: dict[Any, list[tuple[Any, Any]]] = defaultdict(list)
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    has_br_sql, br_join = "FALSE", ""
    if bridges:
        eps = list({str(x) for u, v in bridges for x in (u, v)})
        raw_con.register("_fused_bridge_eps", pa.table({"uid": pa.array(eps, type=pa.string())}))
        br_join = "LEFT JOIN (SELECT DISTINCT m.cluster_id, TRUE AS has_br FROM _fused_multi_clusters m JOIN _fused_bridge_eps b ON CAST(m.unique_id AS VARCHAR) = b.uid) br ON ms.cluster_id = br.cluster_id "
        has_br_sql = "COALESCE(br.has_br, FALSE)"
    try:
        hb_edge_limit = max(HAIRBALL_EDGE_LIMIT, hairball_node_cutoff * 10)
        susp_rows = con.execute(
            f"SELECT ms.cluster_id, ms.cluster_size, ms.density, (ms.cluster_size > {hairball_node_cutoff} OR ms.n_edges > {hb_edge_limit}) AS is_hb, {has_br_sql} AS has_br "  # noqa: S608
            f"FROM _fused_multi_stats ms {br_join}"
            f"WHERE ms.cluster_size > {hairball_node_cutoff} OR ms.n_edges > {hb_edge_limit} OR ({has_br_sql} AND ms.cluster_size >= 3) "
            "OR (ms.density < 0.5 AND ms.cluster_size >= 3) OR ms.cluster_size > 20 "
            "ORDER BY is_hb DESC, ms.cluster_size DESC, ms.density ASC, CAST(ms.cluster_id AS VARCHAR) ASC LIMIT 100"
        ).fetchall()
        if bridges and (br_cids := [str(r[0]) for r in susp_rows if r[4]]):
            q_n2c = "SELECT CAST(m.unique_id AS VARCHAR), m.cluster_id FROM _fused_multi_clusters m JOIN _fused_bridge_eps b ON CAST(m.unique_id AS VARCHAR) = b.uid WHERE CAST(m.cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"
            n2c = {str(u_val): cid_val for u_val, cid_val in con.execute(q_n2c, [br_cids]).fetchall()}
            for u, v in bridges:
                if (cid_u := n2c.get(str(u))) is not None:
                    bridges_by_cid[cid_u].append((u, v))
    finally:
        if bridges:
            with contextlib.suppress(Exception):
                raw_con.unregister("_fused_bridge_eps")
    topo = topo_by_cid or {}
    susp = [
        _format_suspicious_item(
            cid,
            int(sz),
            float(dens),
            bool(is_hb),
            bridges_by_cid.get(cid) or bridges_by_cid.get(str(cid), []),
            hairball_node_cutoff,
            is_ktruss_hb=topo.get(str(cid), (bool(is_hb), None))[0],
            maxst_conf=topo[str(cid)][1] if str(cid) in topo else None,
        )
        for cid, sz, dens, is_hb, _ in susp_rows
    ]
    seen_cids = {str(item["cluster_id"]) for item in susp}
    extra_hb_cids = [cid_s for cid_s, (is_khb, _) in topo.items() if is_khb and cid_s not in seen_cids]
    if extra_hb_cids and len(susp) < 100:
        ex_rows = con.execute(
            "SELECT cluster_id, cluster_size, density FROM _fused_multi_stats WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) ORDER BY cluster_size DESC, density ASC",
            [extra_hb_cids[: 100 - len(susp)]],
        ).fetchall()
        for cid, sz, dens in ex_rows:
            susp.append(
                _format_suspicious_item(
                    cid,
                    int(sz),
                    float(dens),
                    False,
                    [],
                    hairball_node_cutoff,
                    is_ktruss_hb=True,
                    maxst_conf=topo[str(cid)][1],
                )
            )
    return susp, dens_sum


def _graph_metrics_uid_exprs(
    con: duckdb.DuckDBPyConnection,
    c_ident: str,
    c_uid: str,
    q_c_uid: str,
    c_cols: set[str],
    edge_sql: str,
    edge_cols: list[str],
    q_el: str,
    q_er: str,
    src_canon_map: Mapping[str, str],
    cfg: Mapping[str, Any] | None,
) -> tuple[str, str, str, str, str, str, str]:
    has_ms = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c in edge_cols}
    if has_ms and "source_dataset" in c_cols:
        cl_l_cmp = _qualify_uid_sql(f"cl.{q_c_uid}", "cl.source_dataset", src_canon_map, lower_pfx=True)
        cl_r_cmp = _qualify_uid_sql(f"cr.{q_c_uid}", "cr.source_dataset", src_canon_map, lower_pfx=True)
        cl_l_uid = _qualify_uid_sql(f"cl.{q_c_uid}", "cl.source_dataset", src_canon_map)
        cl_r_uid = _qualify_uid_sql(f"cr.{q_c_uid}", "cr.source_dataset", src_canon_map)
        m_uid = f"{_qualify_uid_sql(q_c_uid, 'source_dataset', src_canon_map)} AS unique_id"
        qualify_edges = True
    else:
        edge_srcs = (
            f"SELECT DISTINCT {su.canon_src_sql('source_dataset_l', src_canon_map, default_empty=None)} AS s FROM ({edge_sql}) WHERE source_dataset_l IS NOT NULL "  # noqa: S608
            f"UNION SELECT DISTINCT {su.canon_src_sql('source_dataset_r', src_canon_map, default_empty=None)} AS s FROM ({edge_sql}) WHERE source_dataset_r IS NOT NULL"
        )
        qualify_edges = bool(
            has_ms
            and not _is_explicit_single_dedupe(cfg)
            and _clusters_fully_source_prefixed(con, c_ident, q_c_uid, edge_srcs, cfg=cfg)
        )
        if qualify_edges:
            cl_l_cmp = _strip_pfx_uid_sql(f"cl.{q_c_uid}", src_canon_map, lower_pfx=True)
            cl_r_cmp = _strip_pfx_uid_sql(f"cr.{q_c_uid}", src_canon_map, lower_pfx=True)
            cl_l_uid = _strip_pfx_uid_sql(f"cl.{q_c_uid}", src_canon_map)
            cl_r_uid = _strip_pfx_uid_sql(f"cr.{q_c_uid}", src_canon_map)
            m_uid = f"{_strip_pfx_uid_sql(q_c_uid, src_canon_map)} AS unique_id"
        else:
            cl_l_cmp, cl_r_cmp = f"CAST(cl.{q_c_uid} AS VARCHAR)", f"CAST(cr.{q_c_uid} AS VARCHAR)"
            cl_l_uid, cl_r_uid = "p.uid_l", "p.uid_r"
            m_uid = f"{q_c_uid} AS unique_id" if c_uid != "unique_id" else "unique_id"
    raw_l, raw_r = (
        (
            _qualify_uid_sql(f"e.{q_el}", "e.source_dataset_l", src_canon_map, lower_pfx=True),
            _qualify_uid_sql(f"e.{q_er}", "e.source_dataset_r", src_canon_map, lower_pfx=True),
        )
        if qualify_edges
        else (f"e.{q_el}", f"e.{q_er}")
    )
    return raw_l, raw_r, cl_l_cmp, cl_r_cmp, cl_l_uid, cl_r_uid, m_uid


def _active_edge_weight_clauses(edge_cols: Sequence[str]) -> tuple[str, str, str]:
    col_set = {c.lower() for c in edge_cols}
    has_mw, has_mp = "match_weight" in col_set, "match_probability" in col_set
    if has_mw:
        mw_val = "TRY_CAST(e.match_weight AS DOUBLE)"
        sig_mw = f"1.0 / (1.0 + POW(2.0, -LEAST(1000.0, GREATEST(-1000.0, {mw_val}))))"
        mp_sel = (
            f"CASE WHEN e.match_probability IS NOT NULL AND isfinite(TRY_CAST(e.match_probability AS DOUBLE)) "
            f"THEN LEAST(1.0, GREATEST(0.0, TRY_CAST(e.match_probability AS DOUBLE))) ELSE {sig_mw} END"
            if has_mp
            else sig_mw
        )
        return mw_val, mp_sel, f"WHERE e.match_weight IS NOT NULL AND isfinite({mw_val})"
    mp_sel = (
        "CASE WHEN e.match_probability IS NOT NULL AND isfinite(TRY_CAST(e.match_probability AS DOUBLE)) "
        "THEN LEAST(1.0, GREATEST(0.0, TRY_CAST(e.match_probability AS DOUBLE))) ELSE 0.5::DOUBLE END"
        if has_mp
        else "0.5::DOUBLE"
    )
    return "0.0::DOUBLE", mp_sel, ""


def compute_cluster_graph_metrics(
    con: duckdb.DuckDBPyConnection,
    clusters_table: str,
    scored_dir: Path | Sequence[Path | str] | str | None = None,
    scored_table: str | None = None,
    threshold_match_weight: float = 0.0,
    truth_col: str | None = None,
    hairball_node_cutoff: int = HAIRBALL_NODE_LIMIT,
    cfg: Mapping[str, Any] | None = None,
) -> GraphMetricsSummary:
    if isinstance(threshold_match_weight, bool) or not math.isfinite(float(threshold_match_weight)):
        raise ValueError(f"threshold_match_weight must be finite, got {threshold_match_weight!r}")
    hb_limit = max(1, int(hairball_node_cutoff))
    c_ident = su.escape_identifier(clusters_table.strip('"'))
    if (
        not su.table_exists(con, clusters_table)
        or not (tot_row := con.execute(f"SELECT COUNT(*) FROM {c_ident}").fetchone())  # noqa: S608
        or int(tot_row[0]) == 0
    ):
        return GraphMetricsSummary(truth_col=truth_col, hairball_node_cutoff=hb_limit)
    c_cols_map = {c.lower(): c for c in su.describe_cols(con, clusters_table)}
    c_cols = set(c_cols_map)
    c_uid = c_cols_map.get("unique_id") or c_cols_map.get("id") or "unique_id"
    q_c_uid = su.escape_identifier(c_uid)
    src_canon_map = _configured_source_canon_map(cfg)
    sz_expr = (
        f"COUNT(DISTINCT {_qualify_uid_sql(q_c_uid, 'source_dataset', src_canon_map, lower_pfx=True)})::INT"
        if "source_dataset" in c_cols
        else f"COUNT(DISTINCT {q_c_uid})::INT"
    )
    try:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_cluster_sizes AS SELECT cluster_id, {sz_expr} AS cluster_size FROM {c_ident} GROUP BY cluster_id"  # noqa: S608
        )
        if not (
            hist_rows := con.execute(
                "SELECT cluster_size, COUNT(*)::INT FROM _fused_cluster_sizes GROUP BY cluster_size ORDER BY cluster_size"
            ).fetchall()
        ):
            return GraphMetricsSummary(truth_col=truth_col, hairball_node_cutoff=hb_limit)
        tot_cl, sng = sum(int(cnt) for _, cnt in hist_rows), sum(int(cnt) for sz, cnt in hist_rows if sz == 1)
        multi_cl, max_sz, sz_hist = (
            tot_cl - sng,
            max(int(sz) for sz, _ in hist_rows),
            {str(sz): int(cnt) for sz, cnt in hist_rows},
        )
        edge_sql, _ = _resolve_edge_source(con, scored_dir, scored_table)
        inc_cent = int(tot_row[0]) <= 10_000
        if edge_sql is None or multi_cl == 0:
            nc_uid = (
                _qualify_uid_sql(q_c_uid, "source_dataset", src_canon_map) if "source_dataset" in c_cols else q_c_uid
            )
            nc = {u: 1.0 for (u,) in con.execute(f"SELECT {nc_uid} FROM {c_ident}").fetchall()} if inc_cent else {}  # noqa: S608
            q_lg = f"SELECT cluster_id, cluster_size FROM _fused_cluster_sizes WHERE cluster_size > 20 OR cluster_size > {hb_limit} ORDER BY cluster_size DESC, CAST(cluster_id AS VARCHAR) ASC LIMIT 100"  # noqa: S608
            lg_rows = con.execute(q_lg).fetchall() if multi_cl > 0 else []
            susp = [_format_suspicious_item(cid, int(s), 1.0, int(s) > hb_limit, [], hb_limit) for cid, s in lg_rows]
            return GraphMetricsSummary(
                tot_cl,
                sng,
                multi_cl,
                max_sz,
                sz_hist,
                {"mean_density": 1.0, "min_density": 1.0, "max_density": 1.0},
                nc,
                [],
                susp,
                truth_col=truth_col,
                hairball_node_cutoff=hb_limit,
            )
        edge_cols: list[str] = []
        with contextlib.suppress(Exception):
            edge_cols = [str(c[0]) for c in con.execute(f"DESCRIBE ({edge_sql})").fetchall()]
        pref_uid = _preferred_pair_uid(cfg)
        q_el = su.escape_identifier(
            su.resolve_pair_id_col(edge_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l"
        )
        q_er = su.escape_identifier(
            su.resolve_pair_id_col(edge_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r"
        )
        raw_l, raw_r, cl_l_cmp, cl_r_cmp, cl_l_uid, cl_r_uid, m_uid = _graph_metrics_uid_exprs(
            con, c_ident, c_uid, q_c_uid, c_cols, edge_sql, edge_cols, q_el, q_er, src_canon_map, cfg
        )
        min_gm_sz = 2 if inc_cent else 3
        mw_sel, mp_sel, mw_where = _active_edge_weight_clauses(edge_cols)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_active_edges AS WITH src_edges AS ({edge_sql}), prep AS (SELECT {raw_l} AS uid_l, {raw_r} AS uid_r, {mw_sel} AS match_weight, {mp_sel}::DOUBLE AS match_probability FROM src_edges e {mw_where}) "  # noqa: S608
            f"SELECT CASE WHEN CAST({cl_l_uid} AS VARCHAR) <= CAST({cl_r_uid} AS VARCHAR) THEN {cl_l_uid} ELSE {cl_r_uid} END AS unique_id_l, CASE WHEN CAST({cl_l_uid} AS VARCHAR) <= CAST({cl_r_uid} AS VARCHAR) THEN {cl_r_uid} ELSE {cl_l_uid} END AS unique_id_r, "
            f"MAX(p.match_weight) AS match_weight, MAX(p.match_probability)::DOUBLE AS match_probability, cl.cluster_id AS cluster_id FROM prep p JOIN {c_ident} cl ON CAST(p.uid_l AS VARCHAR) = {cl_l_cmp} JOIN {c_ident} cr ON CAST(p.uid_r AS VARCHAR) = {cl_r_cmp} "
            f"WHERE p.match_weight >= {float(threshold_match_weight)} AND CAST(p.uid_l AS VARCHAR) != CAST(p.uid_r AS VARCHAR) AND cl.cluster_id = cr.cluster_id GROUP BY 1, 2, 5;"
        )
        _build_multi_stats(con)
        has_cands, clique_nc = _prepare_gm_candidates(con, c_ident, m_uid, min_gm_sz, hb_limit, inc_cent=inc_cent)
        if has_cands:
            nc, bridges, _ = sc.compute_splink_graph_metrics(
                con=con,
                clusters_table="_fused_multi_clusters",
                edges_table="_fused_active_edges_filtered",
                include_node_centrality=inc_cent,
                include_cluster_density=False,
                hairball_node_cutoff=hb_limit,
            )
            if clique_nc:
                nc = {**clique_nc, **nc}
        else:
            nc, bridges = clique_nc, []
        topo_by_cid = _compute_ktruss_and_maxst_by_cluster(con, seed=su.resolve_project_seed(cfg))
        susp, dens_sum = _query_suspicious_and_density(
            con, bridges, sng, tot_cl, hairball_node_cutoff=hb_limit, topo_by_cid=topo_by_cid
        )
        ktruss_cnt = sum(1 for is_khb, _ in topo_by_cid.values() if is_khb)
        min_conf = min((conf for _, conf in topo_by_cid.values()), default=None)
        return GraphMetricsSummary(
            tot_cl,
            sng,
            multi_cl,
            max_sz,
            sz_hist,
            dens_sum,
            nc,
            bridges,
            susp,
            truth_col=truth_col,
            hairball_node_cutoff=hb_limit,
            ktruss_hairball_count=ktruss_cnt,
            min_maxst_confidence=min_conf,
        )
    finally:
        for t in (
            "_fused_cluster_sizes",
            "_fused_multi_clusters",
            "_fused_active_edges",
            "_fused_active_edges_filtered",
            "_fused_multi_stats",
            "_fused_gm_cands",
        ):
            su.drop_rel(con, t)
