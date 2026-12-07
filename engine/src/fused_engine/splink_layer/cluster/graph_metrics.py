"""Batched igraph/Splink cluster graph metrics computation with clique shortcuts and hairball gating."""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING, Any, cast

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.cluster.common import (
    GM_BATCH_EDGE_LIMIT,
    GM_MAX_NON_CLIQUE_EDGES,
    GM_TOP_CANDIDATE_CLUSTERS,
    _cols_sql,
    _drop_tbls,
    _fetch_chunk_size,
    _pkg_attr,
)
from fused_engine.splink_layer.cluster.gm_subtables import _adapt_gm_subtables, _prepare_gm_single_pass
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.sqlutil import escape_identifier, iter_rows

if TYPE_CHECKING:
    from fused_engine.splink_layer.cluster.common import _Con

logger = logging.getLogger(__name__)


def _read_splink_gm_outputs(
    con: _Con,
    gm: Any,
    include_node_centrality: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
    bridges: list[tuple[Any, Any]],
    *,
    include_cluster_density: bool = True,
) -> None:
    chunk_sz = _fetch_chunk_size()
    if include_cluster_density:
        cl_q = escape_identifier(gm.clusters.physical_name)
        q_cl = f"SELECT cluster_id, CASE WHEN density IS NULL THEN 1.0 ELSE LEAST(1.0, GREATEST(0.0, CAST(density AS DOUBLE))) END FROM {cl_q} WHERE COALESCE(n_nodes, 0) > 1"  # noqa: S608
        for cid, rd in iter_rows(con, q_cl, chunk_size=chunk_sz):
            dens[cid] = float(rd)
    if include_node_centrality:
        nd_q = escape_identifier(gm.nodes.physical_name)
        for cuid, ncv in iter_rows(
            con,
            f"SELECT composite_unique_id, node_centrality FROM {nd_q}",  # noqa: S608
            chunk_size=chunk_sz,
        ):
            cent[cuid] = round(float(ncv or 0.0), 4)
    ed_q = escape_identifier(gm.edges.physical_name)
    for u, v in iter_rows(
        con,
        f"SELECT composite_unique_id_l, composite_unique_id_r FROM {ed_q} WHERE is_bridge",  # noqa: S608
        chunk_size=chunk_sz,
    ):
        bridges.append((u, v) if str(u) <= str(v) else (v, u))


def _has_rows(con: _Con, tbl: str) -> bool:
    return con.execute(f"SELECT 1 FROM {escape_identifier(tbl)} LIMIT 1").fetchone() is not None  # noqa: S608


def _run_splink_gm(
    con: _Con,
    cs: str,
    es: str,
    *,
    include_node_centrality: bool,
    include_cluster_density: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
    bridges: list[tuple[Any, Any]],
) -> None:
    create_linker = _pkg_attr("create_splink_linker", create_splink_linker)
    lnk = create_linker(con, cs, {"link_type": "dedupe_only", "comparisons": []}, validate_settings=False)
    dp: Any = None
    dc: Any = None
    gm: Any = None
    try:
        dp = cast("_c.SplinkDataFrame", cast("Any", lnk)._table_to_splink_dataframe(es, es))
        dc = cast("_c.SplinkDataFrame", cast("Any", lnk)._table_to_splink_dataframe(cs, cs))
        gm = lnk.clustering.compute_graph_metrics(dp, dc, threshold_match_probability=0.0)
        _read_splink_gm_outputs(
            con, gm, include_node_centrality, cent, dens, bridges, include_cluster_density=include_cluster_density
        )
    finally:
        if gm is not None:
            _c.drop_sdfs(getattr(gm, "nodes", None), getattr(gm, "edges", None), getattr(gm, "clusters", None))
        _c.drop_sdfs(dp, dc)
        _c.drop_created_tables(con, lnk)


def _fill_clique_metrics(
    con: _Con,
    cs: str,
    cstats: str,
    *,
    include_node_centrality: bool,
    include_cluster_density: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
) -> None:
    chunk_sz = _fetch_chunk_size()
    if include_cluster_density:
        for (rc,) in iter_rows(con, f'SELECT rc FROM "{cstats}" WHERE is_clique', chunk_size=chunk_sz):  # noqa: S608
            dens[rc] = 1.0
    if include_node_centrality:
        q_nodes = f'SELECT DISTINCT c.unique_id FROM {escape_identifier(cs)} c JOIN "{cstats}" s ON CAST(c.cluster_id AS VARCHAR) = s.cid WHERE s.is_clique'  # noqa: S608
        for (uid,) in iter_rows(con, q_nodes, chunk_size=chunk_sz):
            cent[uid] = 1.0


def _fill_uncovered_density(con: _Con, cstats: str, sel_t: str | None, dens: dict[Any, float]) -> None:
    where = f'NOT is_clique AND cid NOT IN (SELECT cid FROM "{sel_t}")' if sel_t else "NOT is_clique"  # noqa: S608
    for rc, d_val in iter_rows(
        con,
        f'SELECT rc, density FROM "{cstats}" WHERE {where}',  # noqa: S608
        chunk_size=_fetch_chunk_size(),
    ):
        dens[rc] = float(d_val)


def _select_gm_candidate_clusters(con: _Con, cstats: str, cand_edges: int, drop_tbls: list[str]) -> str:
    sel_t = f"_fused_gm_sel_{uuid.uuid4().hex[:8]}"
    drop_tbls.append(sel_t)
    max_nc = int(_pkg_attr("GM_MAX_NON_CLIQUE_EDGES", GM_MAX_NON_CLIQUE_EDGES))
    if cand_edges > max_nc:
        top_k = max(1, int(_pkg_attr("GM_TOP_CANDIDATE_CLUSTERS", GM_TOP_CANDIDATE_CLUSTERS)))
        logger.info(
            "Capping igraph graph metrics to top %d non-clique clusters (%d edges > %d limit)",
            top_k,
            cand_edges,
            max_nc,
        )
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{sel_t}" AS SELECT cid, n_edges FROM "{cstats}" WHERE NOT is_clique AND n_edges > 0 '  # noqa: S608
            f"ORDER BY (n_nodes > 20 OR (density < 0.5 AND n_nodes >= 3)) DESC, n_nodes DESC, density ASC, cid ASC LIMIT {top_k}"
        )
    else:
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{sel_t}" AS SELECT cid, n_edges FROM "{cstats}" WHERE NOT is_clique AND n_edges > 0'  # noqa: S608
        )
    return sel_t


def _run_splink_gm_batch(
    con: _Con,
    cs: str,
    es: str,
    batch_cids: list[str],
    *,
    include_node_centrality: bool,
    include_cluster_density: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
    bridges: list[tuple[Any, Any]],
) -> None:
    tok = uuid.uuid4().hex[:8]
    b_ids, b_cs, b_es = f"_fused_gm_bids_{tok}", f"_fused_gm_bcs_{tok}", f"_fused_gm_bes_{tok}"
    cs_q, es_q = escape_identifier(cs), escape_identifier(es)
    cs_cols = _cols_sql(con, cs_q)
    es_cols = _cols_sql(con, es_q, "e", exclude={"__gm_cid"})
    try:
        con.execute(f'CREATE OR REPLACE TEMP TABLE "{b_ids}" AS SELECT UNNEST(?::VARCHAR[]) AS cid', [batch_cids])
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{b_cs}" AS SELECT {cs_cols} FROM {cs_q} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT cid FROM "{b_ids}")'  # noqa: S608
        )
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{b_es}" AS SELECT {es_cols} FROM {es_q} e WHERE e.__gm_cid IN (SELECT cid FROM "{b_ids}")'  # noqa: S608
        )
        _run_splink_gm(
            con,
            b_cs,
            b_es,
            include_node_centrality=include_node_centrality,
            include_cluster_density=include_cluster_density,
            cent=cent,
            dens=dens,
            bridges=bridges,
        )
    finally:
        _drop_tbls(con, b_ids, b_cs, b_es)


def _execute_gm_batches(
    con: _Con,
    cs: str,
    es: str,
    sel_t: str,
    batch_limit: int,
    *,
    all_covered: bool,
    include_node_centrality: bool,
    include_cluster_density: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
    bridges: list[tuple[Any, Any]],
) -> None:
    batches: list[list[str]] = []
    cur_cids: list[str] = []
    cur_edges = 0
    for cid, ec in iter_rows(
        con,
        f'SELECT cid, n_edges FROM "{sel_t}" ORDER BY n_edges DESC, cid ASC',  # noqa: S608
        chunk_size=_fetch_chunk_size(),
    ):
        ec_i = int(ec or 0)
        if cur_cids and cur_edges + ec_i > batch_limit:
            batches.append(cur_cids)
            cur_cids, cur_edges = [], 0
        cur_cids.append(str(cid))
        cur_edges += ec_i
    if cur_cids:
        batches.append(cur_cids)
    if len(batches) == 1 and all_covered:
        es_q = escape_identifier(es)
        es_clean = f"_fused_gm_es_clean_{uuid.uuid4().hex[:8]}"
        con.execute(
            f'CREATE OR REPLACE TEMP VIEW "{es_clean}" AS SELECT {_cols_sql(con, es_q, exclude={"__gm_cid"})} FROM {es_q}'  # noqa: S608
        )
        try:
            _run_splink_gm(
                con,
                cs,
                es_clean,
                include_node_centrality=include_node_centrality,
                include_cluster_density=include_cluster_density,
                cent=cent,
                dens=dens,
                bridges=bridges,
            )
        finally:
            _drop_tbls(con, es_clean)
        return
    for batch_cids in batches:
        _run_splink_gm_batch(
            con,
            cs,
            es,
            batch_cids,
            include_node_centrality=include_node_centrality,
            include_cluster_density=include_cluster_density,
            cent=cent,
            dens=dens,
            bridges=bridges,
        )


def _run_batched_splink_gm(
    con: _Con,
    cs: str,
    es: str,
    stats_tbl: str,
    drop_tbls: list[str],
    *,
    include_node_centrality: bool,
    include_cluster_density: bool,
    cent: dict[Any, float],
    dens: dict[Any, float],
    bridges: list[tuple[Any, Any]],
) -> None:
    row = con.execute(
        f'SELECT COALESCE(SUM(CASE WHEN NOT is_clique AND n_edges > 0 THEN n_edges ELSE 0 END), 0)::BIGINT, COUNT(*)::BIGINT, COUNT(*) FILTER (WHERE NOT is_clique AND n_edges > 0)::BIGINT FROM "{stats_tbl}"'  # noqa: S608
    ).fetchone()
    cand_edges = int(row[0]) if row is not None else 0
    total_clusters = int(row[1]) if row is not None else 0
    cand_clusters = int(row[2]) if row is not None else 0
    _fill_clique_metrics(
        con,
        cs,
        stats_tbl,
        include_node_centrality=include_node_centrality,
        include_cluster_density=include_cluster_density,
        cent=cent,
        dens=dens,
    )
    if cand_edges == 0:
        if include_cluster_density:
            _fill_uncovered_density(con, stats_tbl, None, dens)
        return
    sel_t = _select_gm_candidate_clusters(con, stats_tbl, cand_edges, drop_tbls)
    if include_cluster_density:
        _fill_uncovered_density(con, stats_tbl, sel_t, dens)
    max_nc = int(_pkg_attr("GM_MAX_NON_CLIQUE_EDGES", GM_MAX_NON_CLIQUE_EDGES))
    batch_lim = max(1, int(_pkg_attr("GM_BATCH_EDGE_LIMIT", GM_BATCH_EDGE_LIMIT)))
    all_covered = total_clusters == cand_clusters and cand_edges <= max_nc
    _execute_gm_batches(
        con,
        cs,
        es,
        sel_t,
        batch_lim,
        all_covered=all_covered,
        include_node_centrality=include_node_centrality,
        include_cluster_density=include_cluster_density,
        cent=cent,
        dens=dens,
        bridges=bridges,
    )


def compute_splink_graph_metrics(
    con: _Con,
    clusters_table: str,
    edges_table: str,
    *,
    include_node_centrality: bool = True,
    include_cluster_density: bool = True,
    hairball_node_cutoff: int = 500,
) -> tuple[dict[Any, float], list[tuple[Any, Any]], dict[Any, float]]:
    cs, es, cstats, hb_dens, drop_tbls = _prepare_gm_single_pass(
        con,
        clusters_table,
        edges_table,
        hairball_node_cutoff=hairball_node_cutoff,
        include_cluster_density=include_cluster_density,
    )
    cent, dens, bridges = dict[Any, float](), dict(hb_dens), list[tuple[Any, Any]]()
    try:
        if cstats is not None and _has_rows(con, cs) and _has_rows(con, edges_table):
            cs, es = _adapt_gm_subtables(con, cs, es, drop_tbls)
            _run_batched_splink_gm(
                con,
                cs,
                es,
                cstats,
                drop_tbls,
                include_node_centrality=include_node_centrality,
                include_cluster_density=include_cluster_density,
                cent=cent,
                dens=dens,
                bridges=bridges,
            )
    finally:
        _drop_tbls(con, *drop_tbls)
    return cent, sorted(bridges, key=lambda b: (str(b[0]), str(b[1]))), dens
