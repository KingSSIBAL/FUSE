"""Single-pass hairball filtering and schema adaptation for Splink graph-metrics subtables."""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING, Any

from fused_engine.splink_layer.cluster.common import _cols_sql, _drop_tbls, _fetch_chunk_size
from fused_engine.sqlutil import escape_identifier, iter_rows, qualify_uid_sql
from fused_engine.sqlutil.identifiers import injective_pair_key_sql

if TYPE_CHECKING:
    from fused_engine.splink_layer.cluster.common import _Con

logger = logging.getLogger(__name__)


def _gm_join_exprs(con: _Con, ct_q: str, et_q: str) -> tuple[str, str, str, str, str]:
    c_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {ct_q}").fetchall()}
    node_col = "node_id" if "node_id" in c_cols else "unique_id"
    node_id_q = escape_identifier(node_col)
    e_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {et_q}").fetchall()}
    use_src = "source_dataset_l" in e_cols and "source_dataset_r" in e_cols and "source_dataset" in c_cols
    el_col, er_col = (
        ("node_id_l" if "node_id_l" in e_cols else "unique_id_l"),
        ("node_id_r" if "node_id_r" in e_cols else "unique_id_r"),
    )
    n_expr = qualify_uid_sql(node_id_q, "source_dataset") if use_src else node_id_q
    e_ul = qualify_uid_sql(f"e.{el_col}", "e.source_dataset_l") if use_src else f"CAST(e.{el_col} AS VARCHAR)"
    e_ur = qualify_uid_sql(f"e.{er_col}", "e.source_dataset_r") if use_src else f"CAST(e.{er_col} AS VARCHAR)"
    cl_u = qualify_uid_sql(f"cl.{node_col}", "cl.source_dataset") if use_src else f"CAST(cl.{node_col} AS VARCHAR)"
    cr_u = qualify_uid_sql(f"cr.{node_col}", "cr.source_dataset") if use_src else f"CAST(cr.{node_col} AS VARCHAR)"
    return n_expr, e_ul, e_ur, f"{cl_u} = {e_ul}", f"{cr_u} = {e_ur}"


def _empty_multi_gm_result(
    con: _Con, clusters_table: str, edges_table: str, ct_q: str, et_q: str, tok: str, drops: list[str], *, has_sng: bool
) -> tuple[str, str, str | None, dict[Any, float], list[str]]:
    _drop_tbls(con, *drops)
    if has_sng:
        cs_e0, es_e0 = f"_fused_gm_sub_clust_{tok}", f"_fused_gm_sub_edges_{tok}"
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{cs_e0}" AS SELECT {_cols_sql(con, ct_q)} FROM {ct_q} WHERE 1=0; CREATE OR REPLACE TEMP TABLE "{es_e0}" AS SELECT {_cols_sql(con, et_q)} FROM {et_q} WHERE 1=0;'  # noqa: S608
        )
        return cs_e0, es_e0, None, {}, [cs_e0, es_e0]
    return clusters_table, edges_table, None, {}, []


def _build_gm_intra_tables(
    con: _Con, ct_q: str, et_q: str, hn_t: str, tok: str, drops: list[str], *, e_ul: str, e_ur: str, jl: str, jr: str
) -> tuple[str, str, str]:
    mc_t, ie_t, hs_t = f"_fused_gm_mc_{tok}", f"_fused_gm_ie_{tok}", f"_fused_gm_hs_{tok}"
    cs_c, cs_e = _cols_sql(con, ct_q, "c"), _cols_sql(con, et_q, "e")
    con.execute(
        f'CREATE OR REPLACE TEMP TABLE "{mc_t}" AS SELECT {cs_c} FROM {ct_q} c JOIN "{hn_t}" n ON CAST(c.cluster_id AS VARCHAR) = n.cid WHERE n.n_nodes > 1'  # noqa: S608
    )
    drops.append(mc_t)
    pair_col = injective_pair_key_sql(e_ul, e_ur)
    con.execute(
        f'CREATE OR REPLACE TEMP TABLE "{ie_t}" AS SELECT CAST(cl.cluster_id AS VARCHAR) AS __gm_cid, ({e_ul} != {e_ur}) AS __gm_ns, {pair_col} AS __gm_pair, {cs_e} '  # noqa: S608
        f'FROM {et_q} e JOIN "{mc_t}" cl ON {jl} JOIN "{mc_t}" cr ON {jr} WHERE cl.cluster_id = cr.cluster_id'
    )
    drops.append(ie_t)
    ec_agg = "COUNT(DISTINCT CASE WHEN __gm_ns THEN __gm_pair END)::BIGINT"
    con.execute(
        f'CREATE OR REPLACE TEMP TABLE "{hs_t}" AS '  # noqa: S608
        f'WITH he AS (SELECT __gm_cid AS cid, COUNT(*) FILTER (WHERE __gm_ns)::BIGINT AS raw_ec, {ec_agg} AS n_edges FROM "{ie_t}" GROUP BY __gm_cid) '
        f'SELECT n.rc, n.cid, n.n_nodes, COALESCE(e.raw_ec, 0)::BIGINT AS raw_ec, COALESCE(e.n_edges, 0)::BIGINT AS n_edges FROM "{hn_t}" n LEFT JOIN he e ON n.cid = e.cid WHERE n.n_nodes > 1'
    )
    drops.append(hs_t)
    return mc_t, ie_t, hs_t


def _finalize_gm_subtables(
    con: _Con,
    clusters_table: str,
    mc_t: str,
    ie_t: str,
    hs_t: str,
    tok: str,
    hb_cids: list[str],
    hb_dens: dict[Any, float],
    drops: list[str],
    *,
    hb_limit: int,
    hb_edge_limit: int,
    has_sng: bool,
) -> tuple[str, str, str | None, dict[Any, float], list[str]]:
    cstats_t = f"_fused_gm_cstats_{tok}"
    out_drops: list[str] = [cstats_t]
    con.execute(
        f'CREATE OR REPLACE TEMP TABLE "{cstats_t}" AS '  # noqa: S608
        f"SELECT rc, cid, n_nodes, n_edges, "
        f"LEAST(1.0, GREATEST(0.0, 2.0 * n_edges::DOUBLE / (n_nodes::DOUBLE * (n_nodes::DOUBLE - 1.0)))) AS density, "
        f"(n_nodes >= 3 AND n_edges = (n_nodes * (n_nodes - 1)) // 2) AS is_clique "
        f'FROM "{hs_t}" WHERE n_nodes <= {hb_limit} AND raw_ec <= {hb_edge_limit}'
    )
    ie_cols = _cols_sql(con, f'"{ie_t}"', exclude={"__gm_ns", "__gm_pair"})
    dedup_qual = "QUALIFY ROW_NUMBER() OVER (PARTITION BY __gm_cid, __gm_pair ORDER BY __gm_cid) = 1"
    if not hb_cids:
        cs_out = mc_t if has_sng else clusters_table
        es_out = f"_fused_gm_sub_edges_{tok}"
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{es_out}" AS SELECT {ie_cols} FROM "{ie_t}" WHERE __gm_ns {dedup_qual}'  # noqa: S608
        )
        _drop_tbls(con, *(t for t in drops if t != cs_out))
        out_drops.extend([*([mc_t] if has_sng else ()), es_out])
        return cs_out, es_out, cstats_t, hb_dens, out_drops
    hb_t, cs_out, es_out = f"_fused_gm_hb_{tok}", f"_fused_gm_sub_clust_{tok}", f"_fused_gm_sub_edges_{tok}"
    con.execute(f'CREATE OR REPLACE TEMP TABLE "{hb_t}" AS SELECT UNNEST(?::VARCHAR[]) AS cluster_id', [hb_cids])
    con.execute(
        f'CREATE OR REPLACE TEMP TABLE "{cs_out}" AS SELECT {_cols_sql(con, f"{escape_identifier(mc_t)}", "c")} FROM "{mc_t}" c WHERE CAST(c.cluster_id AS VARCHAR) NOT IN (SELECT cluster_id FROM "{hb_t}" WHERE cluster_id IS NOT NULL); '  # noqa: S608
        f'CREATE OR REPLACE TEMP TABLE "{es_out}" AS SELECT {ie_cols} FROM "{ie_t}" WHERE __gm_ns AND __gm_cid NOT IN (SELECT cluster_id FROM "{hb_t}" WHERE cluster_id IS NOT NULL) {dedup_qual};'
    )
    _drop_tbls(con, *drops)
    out_drops.extend([hb_t, cs_out, es_out])
    return cs_out, es_out, cstats_t, hb_dens, out_drops


def _prepare_gm_single_pass(
    con: _Con,
    clusters_table: str,
    edges_table: str,
    hairball_node_cutoff: int = 500,
    *,
    include_cluster_density: bool = True,
) -> tuple[str, str, str | None, dict[Any, float], list[str]]:
    hb_limit = max(1, int(hairball_node_cutoff))
    hb_edge_limit = max(5000, hb_limit * 10)
    ct_q, et_q = escape_identifier(clusters_table), escape_identifier(edges_table)
    tok = uuid.uuid4().hex[:8]
    hn_t = f"_fused_gm_hn_{tok}"
    drops: list[str] = []
    hb_cids, hb_dens = list[str](), dict[Any, float]()
    try:
        n_expr, e_ul, e_ur, jl, jr = _gm_join_exprs(con, ct_q, et_q)
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "{hn_t}" AS SELECT cluster_id AS rc, CAST(cluster_id AS VARCHAR) AS cid, COUNT(DISTINCT {n_expr})::BIGINT AS n_nodes FROM {ct_q} GROUP BY cluster_id'  # noqa: S608
        )
        drops.append(hn_t)
        sng_row = con.execute(
            f'SELECT EXISTS(SELECT 1 FROM "{hn_t}" WHERE n_nodes <= 1), EXISTS(SELECT 1 FROM "{hn_t}" WHERE n_nodes > 1)'  # noqa: S608
        ).fetchone()
        has_sng = bool(sng_row and sng_row[0])
        if not (sng_row and sng_row[1]):
            return _empty_multi_gm_result(con, clusters_table, edges_table, ct_q, et_q, tok, drops, has_sng=has_sng)
        mc_t, ie_t, hs_t = _build_gm_intra_tables(con, ct_q, et_q, hn_t, tok, drops, e_ul=e_ul, e_ur=e_ur, jl=jl, jr=jr)
        for rc, cid, v, e in iter_rows(
            con,
            f'SELECT rc, cid, n_nodes, n_edges FROM "{hs_t}" WHERE n_nodes > {hb_limit} OR raw_ec > {hb_edge_limit}',  # noqa: S608
            chunk_size=_fetch_chunk_size(),
        ):
            hb_cids.append(str(cid))
            if include_cluster_density:
                mx = float(v) * (float(v) - 1.0) / 2.0
                hb_dens[rc] = hb_dens[str(cid)] = round(min(1.0, max(0.0, float(e) / mx)) if mx > 0 else 1.0, 4)
    except Exception as exc:
        _drop_tbls(con, *drops)
        logger.warning("Failed filtering hairball subtables: %s", exc)
        raise
    return _finalize_gm_subtables(
        con,
        clusters_table,
        mc_t,
        ie_t,
        hs_t,
        tok,
        hb_cids,
        hb_dens,
        drops,
        hb_limit=hb_limit,
        hb_edge_limit=hb_edge_limit,
        has_sng=has_sng,
    )


def _adapt_gm_subtables(con: _Con, cs: str, es: str, drop_tbls: list[str]) -> tuple[str, str]:
    cs_q, es_q = escape_identifier(cs), escape_identifier(es)
    cs_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {cs_q}").fetchall()}
    es_cols = {str(r[0]).lower() for r in con.execute(f"DESCRIBE {es_q}").fetchall()}
    use_src = "source_dataset" in cs_cols and "source_dataset_l" in es_cols and "source_dataset_r" in es_cols
    need_cs_uid = "unique_id" not in cs_cols and "node_id" in cs_cols
    if use_src or need_cs_uid:
        c_node = "node_id" if need_cs_uid else "unique_id"
        uid_e = qualify_uid_sql(c_node, "source_dataset") if use_src else escape_identifier(c_node)
        base_cs = _cols_sql(con, cs_q, exclude={"unique_id"})
        cs_sel = f"{base_cs}, {uid_e} AS unique_id" if base_cs else f"{uid_e} AS unique_id"
        cs_adapt = f"_fused_gm_cs_adapt_{uuid.uuid4().hex[:8]}"
        con.execute(f'CREATE OR REPLACE TEMP VIEW "{cs_adapt}" AS SELECT {cs_sel} FROM {cs_q}')  # noqa: S608
        cs = cs_adapt
        drop_tbls.append(cs_adapt)
    need_uid_l, need_uid_r, need_prob = (
        "unique_id_l" not in es_cols and "node_id_l" in es_cols,
        "unique_id_r" not in es_cols and "node_id_r" in es_cols,
        "match_probability" not in es_cols,
    )
    if use_src or need_uid_l or need_uid_r or need_prob:
        el_col, er_col = ("node_id_l" if need_uid_l else "unique_id_l"), ("node_id_r" if need_uid_r else "unique_id_r")
        excl_es: set[str] = set()
        es_extra: list[str] = []
        if use_src or need_uid_l:
            excl_es.add("unique_id_l")
            es_extra.append(
                f"{qualify_uid_sql(el_col, 'source_dataset_l') if use_src else escape_identifier(el_col)} AS unique_id_l"
            )
        if use_src or need_uid_r:
            excl_es.add("unique_id_r")
            es_extra.append(
                f"{qualify_uid_sql(er_col, 'source_dataset_r') if use_src else escape_identifier(er_col)} AS unique_id_r"
            )
        if need_prob:
            es_extra.append(
                "CASE WHEN match_weight IS NOT NULL AND isfinite(TRY_CAST(match_weight AS DOUBLE)) "
                "THEN 1.0 / (1.0 + POW(2.0, -LEAST(1000.0, GREATEST(-1000.0, TRY_CAST(match_weight AS DOUBLE))))) "
                "ELSE 0.5::DOUBLE END AS match_probability"
                if "match_weight" in es_cols
                else "1.0::DOUBLE AS match_probability"
            )
        base_es = _cols_sql(con, es_q, exclude=excl_es)
        es_sel = ", ".join([base_es, *es_extra]) if base_es else ", ".join(es_extra)
        es_adapt = f"_fused_gm_es_adapt_{uuid.uuid4().hex[:8]}"
        con.execute(f'CREATE OR REPLACE TEMP VIEW "{es_adapt}" AS SELECT {es_sel} FROM {es_q}')  # noqa: S608
        es = es_adapt
        drop_tbls.append(es_adapt)
    return cs, es
