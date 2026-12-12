"""Standalone connected-components clustering on degree>=1 active nodes with singleton union."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from splink import DuckDBAPI
from splink.clustering import cluster_pairwise_predictions_at_threshold as _standalone_cluster

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.cluster.common import _drop_tbls
from fused_engine.sqlutil import escape_identifier

if TYPE_CHECKING:
    from fused_engine.splink_layer.cluster.common import _Con


def _singletons(con: _Con, out_q: str, nid_q: str, all_nodes: str | None) -> None:
    if all_nodes:
        aq = escape_identifier(all_nodes)
        q = f"CREATE OR REPLACE TEMP TABLE {out_q} AS SELECT {nid_q} AS node_id, {nid_q} AS cluster_id FROM (SELECT DISTINCT {nid_q} FROM {aq})"  # noqa: S608
    else:
        q = f"CREATE OR REPLACE TEMP TABLE {out_q} (node_id VARCHAR, cluster_id VARCHAR)"
    con.execute(q)


def cluster_active_nodes_standalone(
    con: _Con,
    active_nodes_table: str | None = None,
    active_edges_table: str = "",
    output_table_name: str = "clusters",
    **kw: Any,
) -> None:
    all_n, nid = kw.get("all_nodes_table"), str(kw.get("node_id_column_name", "unique_id"))
    el, er = (
        str(kw.get("edge_id_column_name_left", "unique_id_l")),
        str(kw.get("edge_id_column_name_right", "unique_id_r")),
    )
    raw, out_q, nid_q = getattr(con, "_raw", con), escape_identifier(output_table_name), escape_identifier(nid)
    if not active_edges_table:
        _singletons(con, out_q, nid_q, all_n)
        return
    tok = uuid.uuid4().hex[:8]
    e_ns, a_nd = f"_fused_active_edges_{tok}", f"_fused_active_nodes_{tok}"
    eq, aq = escape_identifier(e_ns), escape_identifier(a_nd)
    aet_q, el_q, er_q = map(escape_identifier, (active_edges_table, el, er))
    if active_nodes_table:
        ant_q = escape_identifier(str(active_nodes_table))
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {eq} AS SELECT e.{el_q}, e.{er_q} FROM {aet_q} e "  # noqa: S608
            f"WHERE e.{el_q} IS NOT NULL AND e.{er_q} IS NOT NULL AND e.{el_q} != e.{er_q} "
            f"AND EXISTS (SELECT 1 FROM {ant_q} n WHERE CAST(n.{nid_q} AS VARCHAR) = CAST(e.{el_q} AS VARCHAR)) "
            f"AND EXISTS (SELECT 1 FROM {ant_q} n WHERE CAST(n.{nid_q} AS VARCHAR) = CAST(e.{er_q} AS VARCHAR))"
        )
        qn = f"CREATE OR REPLACE TEMP TABLE {aq} AS SELECT DISTINCT {nid_q} FROM {ant_q} WHERE CAST({nid_q} AS VARCHAR) IN (SELECT CAST({el_q} AS VARCHAR) FROM {eq} UNION SELECT CAST({er_q} AS VARCHAR) FROM {eq})"  # noqa: S608
    else:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {eq} AS SELECT {el_q}, {er_q} FROM {aet_q} WHERE {el_q} IS NOT NULL AND {er_q} IS NOT NULL AND {el_q} != {er_q}"  # noqa: S608
        )
        qn = f"CREATE OR REPLACE TEMP TABLE {aq} AS SELECT DISTINCT {nid_q} FROM (SELECT {el_q} AS {nid_q} FROM {eq} UNION ALL SELECT {er_q} AS {nid_q} FROM {eq})"  # noqa: S608
    con.execute(qn)
    if not (cnt := con.execute(f"SELECT COUNT(*) FROM {aq}").fetchone()) or int(cnt[0]) == 0:  # noqa: S608
        _singletons(con, out_q, nid_q, all_n)
        _drop_tbls(con, a_nd, e_ns)
        return
    api = DuckDBAPI(connection=raw)
    ns = api.register(raw.table(a_nd), table_name=f"__splink__input_table_0_{tok}")
    es = api.register(raw.table(e_ns), table_name=f"__splink__input_table_1_{tok}")
    ckw: dict[str, Any] = {
        "db_api": api,
        "node_id_column_name": nid,
        "edge_id_column_name_left": el,
        "edge_id_column_name_right": er,
        "threshold_match_probability": None,
        "threshold_match_weight": None,
    }
    cl_df = None
    try:
        cl_df = _standalone_cluster(ns, es, **ckw)
        rq = escape_identifier(cl_df.physical_name)
        bsql = f"SELECT {nid_q} AS node_id, MIN({nid_q}) OVER (PARTITION BY cluster_id) AS cluster_id FROM {rq}"  # noqa: S608
        qf = (
            f"CREATE OR REPLACE TEMP TABLE {out_q} AS {bsql} UNION ALL SELECT s.{nid_q} AS node_id, s.{nid_q} AS cluster_id FROM (SELECT DISTINCT {nid_q} FROM {escape_identifier(all_n)}) s WHERE NOT EXISTS (SELECT 1 FROM {aq} a WHERE CAST(a.{nid_q} AS VARCHAR) = CAST(s.{nid_q} AS VARCHAR))"  # noqa: S608
            if all_n
            else f"CREATE OR REPLACE TEMP TABLE {out_q} AS {bsql}"
        )
        con.execute(qf)
    finally:
        _c.drop_sdfs(cl_df, ns, es, force=True)
        _drop_tbls(
            con,
            getattr(cl_df, "physical_name", ""),
            a_nd,
            e_ns,
            getattr(ns, "physical_name", ""),
            getattr(es, "physical_name", ""),
        )
        _c.drop_created_tables(con, api)
