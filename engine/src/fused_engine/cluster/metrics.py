"""Graph metrics (P-06, A-06), Extended B-Cubed, and pairwise truth evaluation (P-12, S-02, A-05)."""

from __future__ import annotations

import contextlib
import logging
import sys
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine import sqlutil as su
from fused_engine.splink_layer import cluster as sc
from fused_engine.splink_layer.training import (
    compute_splink_pairwise_truth_space,
    extract_truth_space_metrics_at_threshold,
)

from .correlation import _MAX_KTRUSS_EDGES, _MAX_KTRUSS_NODES, compute_cluster_topology_diagnostics
from .incremental import _configured_source_canon_map, _qualify_uid_sql, _strip_src_pfx

if TYPE_CHECKING:
    import duckdb

    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)
TRUTH_PAIR_CAP, HAIRBALL_NODE_LIMIT, HAIRBALL_EDGE_LIMIT = 50_000_000, 500, 5000
PLACEHOLDER_TRUTH_VALUES: tuple[str, ...] = (
    "",
    "null",
    "none",
    "unknown",
    "na",
    "n/a",
    "nan",
    "-",
    "--",
    "-1",
    "999999",
    "999999999",
    "missing",
    "unassigned",
)


@dataclass
class GraphMetricsSummary:
    total_clusters: int = 0
    singletons: int = 0
    multi_record_clusters: int = 0
    max_cluster_size: int = 0
    size_histogram: dict[str, int] = field(default_factory=dict)
    density_summary: dict[str, float] = field(default_factory=dict)
    node_centrality: dict[Any, float] = field(default_factory=dict)
    bridge_edges: list[tuple[Any, Any]] = field(default_factory=list)
    suspicious_clusters: list[dict[str, Any]] = field(default_factory=list)
    truth_col: str | None = None
    hairball_node_cutoff: int = HAIRBALL_NODE_LIMIT
    ktruss_hairball_count: int = 0
    min_maxst_confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_explicit_single_dedupe(cfg: Mapping[str, Any] | None) -> bool:
    if not cfg:
        return False
    link_mode = su.normalize_link_mode(cfg.get("link_mode"))
    sources = [s for s in (cfg.get("sources") or ()) if not (isinstance(s, Mapping) and s.get("incremental_delta"))]
    return link_mode in ("dedupe", "dedupe_only") and len(sources) == 1


def _strip_pfx_uid_sql(
    col_expr: str, source_canon_map: Mapping[str, str] | None = None, *, lower_pfx: bool = False
) -> str:
    u_str = f"CAST({col_expr} AS VARCHAR)"
    pfx, rest = f"split_part({u_str}, ':', 1)", f"substr({u_str}, strpos({u_str}, ':') + 1)"
    c_pfx = su.canon_src_sql(pfx, source_canon_map, lower=lower_pfx, default_empty=None)
    return f"CASE WHEN strpos({u_str}, ':') > 0 THEN ({c_pfx} || ':' || {rest}) ELSE {u_str} END"


def _extra_known_sources(con: duckdb.DuckDBPyConnection, cfg: Mapping[str, Any] | None) -> tuple[list[str], bool]:
    srcs_cfg = [s for s in ((cfg or {}).get("sources") or ()) if isinstance(s, Mapping)]
    explicit_dedupe = bool(
        cfg and su.normalize_link_mode(cfg.get("link_mode"), default="") in ("dedupe", "dedupe_only")
    )
    active_srcs = srcs_cfg[:1] if explicit_dedupe else srcs_cfg
    out: list[str] = []
    for s in active_srcs:
        for k in ("name", "alias", "table"):
            if isinstance(v := s.get(k), str) and v.strip():
                out.append(_strip_src_pfx(v.strip()))
    tbl_srcs: set[str] = set()
    if not active_srcs:
        with contextlib.suppress(Exception):
            rows = con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' AND (STARTS_WITH(LOWER(table_name), 'norm_') OR STARTS_WITH(LOWER(table_name), 'src_'))"
            ).fetchall()
            tbl_srcs = {_strip_src_pfx(str(t)) for (t,) in rows if t}
            out.extend(sorted(tbl_srcs))
    deduped = list(dict.fromkeys(x for x in out if x))
    is_ms = not explicit_dedupe and (len(active_srcs) > 1 or len(tbl_srcs) > 1)
    if is_ms and "delta" not in {x.lower() for x in deduped}:
        deduped.append("delta")
    return deduped, is_ms


def _clusters_fully_source_prefixed(
    con: duckdb.DuckDBPyConnection, c_ident: str, q_uid: str, srcs_cte_sql: str, cfg: Mapping[str, Any] | None = None
) -> bool:
    if (
        con.execute(f"SELECT 1 FROM {c_ident} WHERE strpos(CAST({q_uid} AS VARCHAR), ':') > 0 LIMIT 1").fetchone()  # noqa: S608
        is None
    ):
        return False
    src_canon_map = _configured_source_canon_map(cfg)
    u_expr = f"CAST(c.{q_uid} AS VARCHAR)"
    c_u_pfx = su.canon_src_sql(f"split_part({u_expr}, ':', 1)", src_canon_map, default_empty=None)
    c_s = su.canon_src_sql("s.s", src_canon_map, default_empty=None)
    pred = f"strpos({u_expr}, ':') > 0 AND {c_u_pfx} = {c_s}"
    extra_srcs, is_ms = _extra_known_sources(con, cfg)
    extra_sql = " UNION ".join(f"SELECT {su.sql_str(s)} AS s" for s in extra_srcs)
    all_srcs_sql = f"SELECT s FROM _srcs{f' UNION {extra_sql}' if extra_sql else ''}"  # noqa: S608
    ms_expr = "TRUE" if is_ms else "(SELECT COUNT(*) FROM _srcs) > 1"
    non_empty_pfx = f"strpos({u_expr}, ':') > 0 AND TRIM(split_part({u_expr}, ':', 1)) != ''"
    row = con.execute(
        f"WITH _srcs AS ({srcs_cte_sql}), _all_srcs AS ({all_srcs_sql}) "  # noqa: S608
        f"SELECT EXISTS (SELECT 1 FROM {c_ident} c JOIN _srcs s ON {pred}) "
        f"AND NOT EXISTS (SELECT 1 FROM {c_ident} c WHERE c.{q_uid} IS NOT NULL AND NOT ("
        f"CASE WHEN {ms_expr} THEN ({non_empty_pfx}) ELSE EXISTS (SELECT 1 FROM _all_srcs s WHERE {pred}) END"
        f"))"
    ).fetchone()
    return bool(row and row[0])


def summarize_cluster_sizes(con: Any, tbl_name: str = "clusters") -> dict[str, Any]:
    h_rows = con.execute(
        f"WITH sizes AS (SELECT cluster_id, COUNT(DISTINCT unique_id) AS sz FROM {su.escape_identifier(tbl_name)} GROUP BY cluster_id) SELECT sz, COUNT(*)::INT FROM sizes GROUP BY sz ORDER BY sz"  # noqa: S608
    ).fetchall()
    tot = sum(int(c) for _, c in h_rows)
    sng = sum(int(c) for s, c in h_rows if int(s) == 1)
    return {
        "total_clusters": tot,
        "singletons": sng,
        "multi_record_clusters": tot - sng,
        "max_cluster_size": max((int(s) for s, _ in h_rows), default=0),
        "total_records": sum(int(s) * int(c) for s, c in h_rows),
        "size_histogram": {str(sz): int(cnt) for sz, cnt in h_rows},
    }


def clean_truth_expr(col_ident: str) -> str:
    ph = ", ".join(su.sql_str(v) for v in PLACEHOLDER_TRUTH_VALUES)
    return f"CASE WHEN {col_ident} IS NULL OR LOWER(TRIM(CAST({col_ident} AS VARCHAR))) IN ({ph}) THEN NULL ELSE TRIM(CAST({col_ident} AS VARCHAR)) END"


def _truth_cardinality_query_sql(
    t_ident: str, resolved: str, cols: Mapping[str, str], *, is_link_only: bool
) -> str | None:
    clean_cid = clean_truth_expr(su.escape_identifier(resolved))
    if not is_link_only:
        return f"WITH cc AS (SELECT {clean_cid} AS cid, COUNT(*)::HUGEINT AS n_c FROM {t_ident} GROUP BY cid) SELECT COALESCE(SUM((n_c * (n_c - 1)) // 2), 0)::HUGEINT, COALESCE(MAX(n_c), 0)::HUGEINT FROM cc WHERE cid IS NOT NULL AND n_c >= 2"  # noqa: S608
    if "source_dataset" not in cols:
        return None
    q_src = su.escape_identifier(cols["source_dataset"])
    c_src = su.canon_src_sql(q_src, default_empty=None)
    return (
        f"WITH cs AS (SELECT {clean_cid} AS cid, {c_src} AS s, COUNT(*)::HUGEINT AS n_cs FROM {t_ident} WHERE {q_src} IS NOT NULL GROUP BY 1, 2), "  # noqa: S608
        "cc AS (SELECT cid, SUM(n_cs)::HUGEINT AS n_c, ((SUM(n_cs)::HUGEINT * SUM(n_cs)::HUGEINT - SUM(n_cs * n_cs)::HUGEINT) // 2) AS p_c FROM cs WHERE cid IS NOT NULL GROUP BY cid) "
        "SELECT COALESCE(SUM(p_c), 0)::HUGEINT, COALESCE(MAX(n_c), 0)::HUGEINT FROM cc WHERE n_c >= 2"
    )


def verify_truth_cluster_cardinality(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    truth_col: str = "__fuse_truth_cluster",
    max_pairs: int = TRUTH_PAIR_CAP,
    *,
    link_type: str | None = None,
) -> int:
    t_ident = su.escape_identifier(table_name.strip('"'))
    cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {t_ident}").fetchall()}
    resolved = (
        cols.get("__fuse_truth_cluster", cols.get("cluster", truth_col))
        if truth_col == "__fuse_truth_cluster"
        else cols.get(truth_col.lower(), truth_col)
    )
    if resolved not in cols.values():
        raise ValueError(f"Truth column '{truth_col}' not found in table '{table_name}'")
    is_lo = su.normalize_link_mode(link_type, default="") in ("link", "link_only")
    q = _truth_cardinality_query_sql(t_ident, resolved, cols, is_link_only=is_lo)
    if q is None:
        return 0
    row = con.execute(q).fetchone()
    total_pairs = int(row[0] or 0) if row else 0
    max_size = int(row[1] or 0) if row else 0
    if total_pairs > max_pairs:
        raise ValueError(
            f"TRUTH_CLUSTER_EXPLOSION: Ground-truth column '{resolved}' generates {total_pairs:,} positive pairs (max cluster size {max_size:,}), exceeding the {max_pairs:,} safety cap. Sanitize placeholder values or choose a true entity ID column."
        )
    return total_pairs


def _has_native_src_colon_pks(
    con: duckdb.DuckDBPyConnection,
    tbl_ident: str,
    q_uid: str,
    q_src: str,
    src_canon_map: Mapping[str, str] | None = None,
    *,
    peer_ident: str | None = None,
    q_peer_uid: str | None = None,
) -> bool:
    u_str = f"CAST({q_uid} AS VARCHAR)"
    c_src = su.canon_src_sql(q_src, src_canon_map, default_empty=None)
    pfx_sql = f"split_part({u_str}, ':', 1)"
    c_pfx = su.canon_src_sql(pfx_sql, src_canon_map, default_empty=None)
    rest = f"substr({u_str}, strpos({u_str}, ':') + 1)"
    row = con.execute(
        f"WITH _p AS (SELECT {u_str} AS u, {c_src} AS s, (strpos({u_str}, ':') > 0 AND {c_pfx} = {c_src}) AS has_sp, {rest} AS r FROM {tbl_ident} WHERE {q_uid} IS NOT NULL AND {q_src} IS NOT NULL) "  # noqa: S608
        "SELECT EXISTS (SELECT 1 FROM _p a JOIN _p b ON a.s = b.s AND a.has_sp AND NOT b.has_sp AND a.r = b.u)"
    ).fetchone()
    if row and row[0]:
        return True
    if peer_ident and q_peer_uid:
        pu = f"CAST({q_peer_uid} AS VARCHAR)"
        p1 = f"split_part({pu}, ':', 1)"
        pr = f"substr({pu}, strpos({pu}, ':') + 1)"
        p2 = f"split_part({pr}, ':', 1)"
        prow = con.execute(
            f"SELECT 1 FROM {peer_ident} WHERE strpos({pu}, ':') > 0 AND strpos({pr}, ':') > 0 AND {su.canon_src_sql(p1, src_canon_map, default_empty=None)} = {su.canon_src_sql(p2, src_canon_map, default_empty=None)} LIMIT 1"  # noqa: S608
        ).fetchone()
        if prow is not None:
            return True
    return False


def _preferred_pair_uid(cfg: Mapping[str, Any] | None) -> str | None:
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


def _pairwise_norm_scored_sql(
    scored_table: str,
    s_cols: Sequence[str],
    sl: str,
    sr: str,
    src_l: str,
    src_r: str,
    t_srcs_sql: str,
    src_canon_map: Mapping[str, str] | None,
    *,
    strip_same_src_pfx: bool = True,
) -> str:
    q_sl, q_sr = su.escape_identifier(src_l), su.escape_identifier(src_r)
    q_ul, q_ur = su.escape_identifier(sl), su.escape_identifier(sr)
    c_sl = su.canon_src_sql(q_sl, src_canon_map, default_empty=None)
    c_sr = su.canon_src_sql(q_sr, src_canon_map, default_empty=None)
    repl = {
        src_l.lower(): f"{c_sl} AS {q_sl}",
        src_r.lower(): f"{c_sr} AS {q_sr}",
        sl.lower(): f"{_qualify_uid_sql(q_ul, q_sl, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_same_src_pfx)} AS {q_ul}",
        sr.lower(): f"{_qualify_uid_sql(q_ur, q_sr, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_same_src_pfx)} AS {q_ur}",
    }
    cols_sql = ", ".join(repl.get(c.lower(), su.escape_identifier(c)) for c in s_cols)
    return f"SELECT {cols_sql} FROM {su.escape_identifier(scored_table)} WHERE {c_sl} IN ({t_srcs_sql}) AND {c_sr} IN ({t_srcs_sql})"  # noqa: S608


def _call_splink_pairwise_truth_space(
    con: duckdb.DuckDBPyConnection,
    scored_table: str,
    truth_table: str,
    uid_col: str,
    clean_truth_sql: str,
    link_type: str | None,
    single_dedupe: bool,
) -> list[dict[str, Any]]:
    runner_mod = sys.modules.get("fused_engine.cluster.runner")
    override = getattr(runner_mod, "compute_splink_pairwise_truth_space", None) if runner_mod is not None else None
    if override is not None and override is not compute_splink_pairwise_truth_space:
        res: list[dict[str, Any]] = override(
            con=con,
            scored_table=scored_table,
            truth_table=truth_table,
            uid_col=uid_col,
            clean_truth_sql=clean_truth_sql,
            link_type=link_type,
            single_dedupe=single_dedupe,
        )
        return res
    return compute_splink_pairwise_truth_space(
        con=con,
        scored_table=scored_table,
        truth_table=truth_table,
        uid_col=uid_col,
        clean_truth_sql=clean_truth_sql,
        link_type=link_type,
        single_dedupe=single_dedupe,
    )


def compute_pairwise_truth_space(
    con: duckdb.DuckDBPyConnection,
    scored_table: str,
    truth_table: str,
    truth_col: str = "cluster",
    link_type: str | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    eff_lt = link_type
    if eff_lt is None and isinstance(cfg, Mapping) and cfg.get("link_mode"):
        eff_lt = su.resolve_link_type(
            dict(cfg), max(1, len(su.resolve_input_tables(con, cfg)) or len(cfg.get("sources") or ()) or 2)
        )
    verify_truth_cluster_cardinality(con, truth_table, truth_col, link_type=eff_lt)
    t_cols = {
        str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {su.escape_identifier(truth_table)}").fetchall()
    }
    s_cols = [str(r[0]) for r in con.execute(f"DESCRIBE {su.escape_identifier(scored_table)}").fetchall()]
    pref_uid = _preferred_pair_uid(cfg)
    sl = su.resolve_pair_id_col(s_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l"
    sr = su.resolve_pair_id_col(s_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r"
    s_base = (
        sl[:-2]
        if sl.lower().endswith("_l") and sr.lower().endswith("_r") and sl[:-2].lower() == sr[:-2].lower()
        else None
    )
    t_uid: str = (t_cols.get(s_base.lower()) if s_base else None) or su.resolve_unique_id_col(con, truth_table, cfg=cfg)
    r_col = t_cols.get(truth_col.lower(), t_cols.get("cluster", truth_col))
    clean_sql, s_lmap = clean_truth_expr(su.escape_identifier(r_col)), {c.lower(): c for c in s_cols}
    tmp_tv: str | None = None
    tmp_sv: str | None = None
    target_scored, target_truth, target_uid = scored_table, truth_table, t_uid
    src_canon_map = _configured_source_canon_map(cfg)
    single_dedupe = _is_explicit_single_dedupe(cfg)
    use_src_norm = (
        "source_dataset" in t_cols and {"source_dataset_l", "source_dataset_r"} <= set(s_lmap) and not single_dedupe
    )
    need_remap = bool(
        s_base
        and s_base.lower() not in t_cols
        and f"{t_uid.lower()}_l" not in s_lmap
        and s_base.lower() != r_col.lower()
    )
    strip_pfx = True
    if use_src_norm:
        strip_pfx = not _has_native_src_colon_pks(
            con,
            su.escape_identifier(truth_table),
            su.escape_identifier(t_uid),
            su.escape_identifier(t_cols["source_dataset"]),
            src_canon_map,
        )
    try:
        if use_src_norm:
            tmp_sv = f"_fused_truth_sc_{uuid.uuid4().hex[:8]}"
            q_tsrc = su.escape_identifier(t_cols["source_dataset"])
            t_srcs_sql = f"SELECT DISTINCT {su.canon_src_sql(q_tsrc, src_canon_map, default_empty=None)} FROM {su.escape_identifier(truth_table)} WHERE {q_tsrc} IS NOT NULL"  # noqa: S608
            sc_sql = _pairwise_norm_scored_sql(
                scored_table,
                s_cols,
                sl,
                sr,
                s_lmap["source_dataset_l"],
                s_lmap["source_dataset_r"],
                t_srcs_sql,
                src_canon_map,
                strip_same_src_pfx=strip_pfx,
            )
            con.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(tmp_sv)} AS {sc_sql}")
            target_scored = tmp_sv
        if need_remap or use_src_norm:
            tmp_tv = f"_fused_truth_uid_{uuid.uuid4().hex[:8]}"
            target_uid = str(s_base) if need_remap else t_uid
            q_tu = su.escape_identifier(t_uid)
            if use_src_norm:
                q_tsrc = su.escape_identifier(t_cols["source_dataset"])
                src_sel = f"{su.canon_src_sql(q_tsrc, src_canon_map, default_empty=None)} AS {q_tsrc}, "
                u_sel = f"{_qualify_uid_sql(q_tu, q_tsrc, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_pfx)} AS {su.escape_identifier(target_uid)}"
            else:
                src_sel = f"{su.escape_identifier(t_cols['source_dataset'])}, " if "source_dataset" in t_cols else ""
                u_sel = f"{q_tu} AS {su.escape_identifier(target_uid)}"
            r_sel = f", {su.escape_identifier(r_col)}" if r_col.lower() != target_uid.lower() else ""
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(tmp_tv)} AS SELECT {src_sel}{u_sel}{r_sel} FROM {su.escape_identifier(truth_table)}"  # noqa: S608
            )
            target_truth = tmp_tv
        return _call_splink_pairwise_truth_space(
            con=con,
            scored_table=target_scored,
            truth_table=target_truth,
            uid_col=target_uid,
            clean_truth_sql=clean_sql,
            link_type=eff_lt,
            single_dedupe=single_dedupe,
        )
    finally:
        su.drop_rel(con, tmp_sv)
        su.drop_rel(con, tmp_tv)


def compute_pairwise_truth_metrics(
    con: duckdb.DuckDBPyConnection,
    scored_table: str,
    truth_table: str,
    truth_col: str = "cluster",
    threshold_weight: float | None = 0.0,
    link_type: str | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    recs = compute_pairwise_truth_space(
        con=con, scored_table=scored_table, truth_table=truth_table, truth_col=truth_col, link_type=link_type, cfg=cfg
    )
    return extract_truth_space_metrics_at_threshold(recs, threshold_weight=threshold_weight)


def _bcubed_join_and_uid_sql(
    con: duckdb.DuckDBPyConnection,
    c_id: str,
    t_id: str,
    c_cols: Mapping[str, str],
    t_cols: Mapping[str, str],
    q_cu: str,
    q_tu: str,
    src_canon_map: Mapping[str, str],
    cfg: Mapping[str, Any] | None,
) -> tuple[str, str, str]:
    if "source_dataset" in c_cols and "source_dataset" in t_cols:
        q_cs = su.escape_identifier(c_cols["source_dataset"])
        q_ts = su.escape_identifier(t_cols["source_dataset"])
        strip_both = not (
            _has_native_src_colon_pks(con, t_id, q_tu, q_ts, src_canon_map)
            or _has_native_src_colon_pks(con, c_id, q_cu, q_cs, src_canon_map)
        )
        c_qual = _qualify_uid_sql(
            f"c.{q_cu}", f"c.{q_cs}", src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_both
        )
        t_qual = _qualify_uid_sql(
            f"t.{q_tu}", f"t.{q_ts}", src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_both
        )
        join_cond = f"{c_qual} = {t_qual} AND {su.canon_src_sql(f'c.{q_cs}', src_canon_map, default_empty=None)} = {su.canon_src_sql(f't.{q_ts}', src_canon_map, default_empty=None)}"
        return join_cond, t_qual, c_qual
    if "source_dataset" in t_cols:
        q_ts = su.escape_identifier(t_cols["source_dataset"])
        t_src_ref = f"t.{q_ts}"
        if not _is_explicit_single_dedupe(cfg):
            t_srcs = f"SELECT DISTINCT {su.canon_src_sql(q_ts, src_canon_map, default_empty=None)} AS s FROM {t_id} WHERE {q_ts} IS NOT NULL"  # noqa: S608
            if _clusters_fully_source_prefixed(con, c_id, q_cu, t_srcs, cfg=cfg):
                strip_t = not _has_native_src_colon_pks(
                    con, t_id, q_tu, q_ts, src_canon_map, peer_ident=c_id, q_peer_uid=q_cu
                )
                ncu = _strip_pfx_uid_sql(f"c.{q_cu}", src_canon_map, lower_pfx=True)
                ntu = _qualify_uid_sql(
                    f"t.{q_tu}", t_src_ref, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_t
                )
                return f"{ncu} = {ntu}", ntu, ncu
        uid_expr = f"CASE WHEN {t_src_ref} IS NULL OR TRIM(CAST({t_src_ref} AS VARCHAR)) = '' THEN CAST(t.{q_tu} AS VARCHAR) ELSE ({su.canon_src_sql(t_src_ref, src_canon_map, default_empty=None)} || ':' || CAST(t.{q_tu} AS VARCHAR)) END"
        return f"CAST(c.{q_cu} AS VARCHAR) = CAST(t.{q_tu} AS VARCHAR)", uid_expr, f"CAST(c.{q_cu} AS VARCHAR)"
    return (
        f"CAST(c.{q_cu} AS VARCHAR) = CAST(t.{q_tu} AS VARCHAR)",
        f"CAST(t.{q_tu} AS VARCHAR)",
        f"CAST(c.{q_cu} AS VARCHAR)",
    )


def compute_bcubed_metrics(
    con: duckdb.DuckDBPyConnection,
    clustered_table: str,
    truth_table: str,
    truth_col: str = "cluster",
    cfg: Mapping[str, Any] | None = None,
    *,
    link_type: str | None = None,
) -> dict[str, float]:
    c_id = su.escape_identifier(clustered_table)
    t_id = su.escape_identifier(truth_table)
    c_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {c_id}").fetchall()}
    t_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {t_id}").fetchall()}
    q_cu = su.escape_identifier(c_cols.get("unique_id", c_cols.get("id", "unique_id")))
    q_tu = su.escape_identifier(su.resolve_unique_id_col(con, truth_table, cfg=cfg))
    clean_sql = clean_truth_expr(
        f"t.{su.escape_identifier(t_cols.get(truth_col.lower(), t_cols.get('cluster', truth_col)))}"
    )
    src_canon_map = _configured_source_canon_map(cfg)
    join_cond, uid_expr, c_uid_expr = _bcubed_join_and_uid_sql(
        con, c_id, t_id, c_cols, t_cols, q_cu, q_tu, src_canon_map, cfg
    )
    eff_lt = su.normalize_link_mode(
        link_type or (cfg.get("link_mode") if isinstance(cfg, Mapping) else None), default=""
    )
    scope_dedupe = (
        "source_dataset" in t_cols and not _is_explicit_single_dedupe(cfg) and eff_lt in ("dedupe", "dedupe_only")
    )
    src_scope_expr = (
        f"COALESCE({su.canon_src_sql(f't.{su.escape_identifier(t_cols["source_dataset"])}', src_canon_map, default_empty=None)}, '')"
        if scope_dedupe
        else "''"
    )
    pred_is_sing = f"(c.{q_cu} IS NULL OR c.cluster_id IS NULL)"
    pred_cid_sql = f"struct_pack(is_singleton := {pred_is_sing}, cluster_id := COALESCE(CAST(c.cluster_id AS VARCHAR), ''), uid := CASE WHEN {pred_is_sing} THEN COALESCE({uid_expr}, '') ELSE '' END)"
    truth_cid_sql = (
        f"struct_pack(is_singleton := ({clean_sql}) IS NULL, "
        f"src := CASE WHEN ({clean_sql}) IS NULL THEN '' ELSE {src_scope_expr} END, "
        f"cid := COALESCE(({clean_sql}), ''), "
        f"uid := CASE WHEN ({clean_sql}) IS NULL THEN COALESCE({uid_expr}, '') ELSE '' END)"
    )
    q = (
        f"WITH joined AS (SELECT {uid_expr} AS uid, {pred_cid_sql} AS pred_cid, {truth_cid_sql} AS truth_cid FROM {t_id} t LEFT JOIN {c_id} c ON {join_cond}), "  # noqa: S608
        "invalid_joined AS (SELECT COUNT(*)::BIGINT AS n FROM (SELECT uid FROM joined GROUP BY uid HAVING uid IS NULL OR COUNT(*) > 1)), "
        f"invalid_clusters AS (SELECT COUNT(*)::BIGINT AS n FROM (SELECT {c_uid_expr} AS cuid FROM {c_id} c GROUP BY 1 HAVING cuid IS NULL OR COUNT(*) > 1)), "
        "pc AS (SELECT pred_cid, COUNT(*)::DOUBLE AS ps FROM joined GROUP BY pred_cid), tc AS (SELECT truth_cid, COUNT(*)::DOUBLE AS ts FROM joined GROUP BY truth_cid), "
        "ic AS (SELECT pred_cid, truth_cid, COUNT(*)::DOUBLE AS isz FROM joined GROUP BY pred_cid, truth_cid) "
        "SELECT COALESCE(SUM((ic.isz * ic.isz) / pc.ps) / NULLIF(SUM(ic.isz), 0), 0.0), "
        "COALESCE(SUM((ic.isz * ic.isz) / tc.ts) / NULLIF(SUM(ic.isz), 0), 0.0), "
        "(SELECT n FROM invalid_joined) + (SELECT n FROM invalid_clusters) "
        "FROM ic JOIN pc ON ic.pred_cid = pc.pred_cid JOIN tc ON ic.truth_cid = tc.truth_cid"
    )
    row = con.execute(q).fetchone()
    if row and int(row[2] or 0) > 0:
        raise ValueError(
            f"BCUBED_INVALID_UIDS: B-Cubed metrics require non-null, unique effective UIDs; found {int(row[2])} invalid UID group(s) across clustered and truth tables."
        )
    b3_p, b3_r = (float(row[0] or 0.0), float(row[1] or 0.0)) if row else (0.0, 0.0)
    return {
        "b3_precision": round(b3_p, 6),
        "b3_recall": round(b3_r, 6),
        "b3_f1": round((2.0 * b3_p * b3_r / (b3_p + b3_r)) if (b3_p + b3_r) > 0.0 else 0.0, 6),
    }


def _src_table_candidates(src_cfg: Mapping[str, Any]) -> tuple[str, list[str]]:
    raw_t, raw_n, raw_a = src_cfg.get("table"), src_cfg.get("name"), src_cfg.get("alias")
    src_key = str(raw_n or raw_t or raw_a or "").strip()
    cands: list[str] = []
    for base in (raw_t, raw_n, raw_a):
        if isinstance(base, str) and (bs := base.strip()):
            cands.extend([bs] if bs.lower().startswith(("norm_", "src_")) else [f"norm_{bs}", f"src_{bs}", bs])
    return src_key, cands


def _resolve_cfg_input_tables(con: Any, cfg: Mapping[str, Any] | None) -> dict[str, str]:
    c = cfg or {}
    if su.normalize_link_mode(c.get("link_mode")) in ("dedupe", "dedupe_only"):
        return su.resolve_input_tables(con, c)
    srcs = [s for s in (c.get("sources") or ()) if isinstance(s, Mapping)]
    if srcs:
        rows = con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()
        by_lower = {str(r[0]).lower(): str(r[0]) for r in rows}
        fnd: dict[str, str] = {}
        for s in srcs:
            src_key, cands = _src_table_candidates(s)
            if src_key and (hit := next((by_lower[cand.lower()] for cand in cands if cand.lower() in by_lower), None)):
                fnd[src_key] = hit
        if fnd:
            return fnd
    return su.resolve_input_tables(con, cfg)


def _resolve_all_truth_entries(  # noqa: C901
    con: Any, store: ProjectStore, truth_col: str | None = None, cfg: Mapping[str, Any] | None = None
) -> list[tuple[str, str, str, str]]:  # ponytail: split when next touched
    eff_cfg = cfg if cfg is not None else store.read_config()
    res = list[tuple[str, str, str, str]]()
    root_t = truth_col or eff_cfg.get("truth_col") or eff_cfg.get("truth_column")
    src_canon_map = _configured_source_canon_map(eff_cfg)
    src_cfg: dict[str, str] = {}
    for s in eff_cfg.get("sources", []):
        if isinstance(s, Mapping) and s.get("truth_col"):
            tc_val = str(s["truth_col"])
            for k in ("name", "alias", "table"):
                if isinstance(sv := s.get(k), str) and sv.strip():
                    src_cfg.setdefault(_strip_src_pfx(sv.strip()).lower(), tc_val)
                    src_cfg.setdefault(sv.strip().lower(), tc_val)
    for src_name, tbl_name in _resolve_cfg_input_tables(con, eff_cfg).items():
        cols: list[str] = []
        with contextlib.suppress(Exception):
            cols = su.describe_cols(con, tbl_name)
        cfg_t = src_cfg.get(src_name.lower()) or src_cfg.get(_strip_src_pfx(src_name).lower())
        if not cols or cfg_t == "__none__" or (not cfg_t and root_t == "__none__"):
            continue
        raw_s = _strip_src_pfx(src_name)
        canon_src = src_canon_map.get(raw_s.lower(), raw_s)
        uid_col, lower_map = (
            su.resolve_unique_id_col(con, tbl_name, cfg=eff_cfg, source_name=canon_src),
            {c.lower(): c for c in cols},
        )
        t_cand = cfg_t or root_t
        if t_cand and str(t_cand).lower() in lower_map:
            res.append((canon_src, tbl_name, uid_col, lower_map[str(t_cand).lower()]))
        elif hit := next((lower_map[c] for c in su.TRUTH_COL_CANDIDATES if c in lower_map), None):
            res.append((canon_src, tbl_name, uid_col, hit))
    return res


def resolve_all_truth_tables(
    con: Any, store: ProjectStore, truth_col: str | None = None, cfg: Mapping[str, Any] | None = None
) -> list[tuple[str, str, str]]:
    return [
        (tbl, uid_c, t_c) for _, tbl, uid_c, t_c in _resolve_all_truth_entries(con, store, truth_col=truth_col, cfg=cfg)
    ]


def _shared_multi_truth_col(all_entries: Sequence[tuple[str, str, str, str]]) -> str:
    if len(all_entries) > 1 and len({t.lower() for *_, t in all_entries}) == 1:
        cand = all_entries[0][3]
        if cand.lower() not in ("unique_id", "source_dataset"):
            return cand
    return "cluster"


def resolve_truth_table_and_col(
    con: Any, store: ProjectStore, truth_col: str | None = None, cfg: Mapping[str, Any] | None = None
) -> tuple[str, str, str] | None:
    eff_cfg = cfg if cfg is not None else store.read_config()
    if not (all_entries := _resolve_all_truth_entries(con, store, truth_col=truth_col, cfg=eff_cfg)):
        return None
    is_active_ms = len(_resolve_cfg_input_tables(con, eff_cfg)) > 1 and not _is_explicit_single_dedupe(eff_cfg)
    if len(all_entries) == 1 and not is_active_ms:
        _, tbl, uid_c, t_c = all_entries[0]
        return (tbl, uid_c, t_c)
    out_tc = _shared_multi_truth_col(all_entries)
    q_tc = su.escape_identifier(out_tc)
    parts = [
        f"SELECT {su.sql_str(src)} AS source_dataset, CAST({su.escape_identifier(u)} AS VARCHAR) AS unique_id, {su.escape_identifier(t)} AS {q_tc} FROM {su.escape_identifier(tbl)}"  # noqa: S608
        for src, tbl, u, t in all_entries
    ]
    con.execute(f'CREATE OR REPLACE TEMP VIEW "_fuse_multi_truth" AS {" UNION ALL ".join(parts)}')
    return ("_fuse_multi_truth", "unique_id", out_tc)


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


def _compute_ktruss_and_maxst_by_cluster(con: duckdb.DuckDBPyConnection) -> dict[str, tuple[bool, float]]:
    meta_rows = con.execute(
        "SELECT CAST(cluster_id AS VARCHAR), cluster_size, n_edges FROM _fused_multi_stats ORDER BY cluster_size DESC, density ASC, CAST(cluster_id AS VARCHAR) ASC LIMIT 200"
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
            topo[cid_s] = (False, 0.0)
    if not elig_sizes:
        return topo
    edges_by_cid: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    q = "SELECT CAST(cluster_id AS VARCHAR), CAST(unique_id_l AS VARCHAR), CAST(unique_id_r AS VARCHAR), match_probability FROM _fused_active_edges WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"
    for cid_r, ul, ur, mp in con.execute(q, [list(elig_sizes)]).fetchall():
        edges_by_cid[str(cid_r)].append((str(ul), str(ur), float(mp) if mp is not None else 0.0))
    for cid_s, sz in elig_sizes.items():
        topo[cid_s] = compute_cluster_topology_diagnostics(sz, edges_by_cid.get(cid_s, []))
    return topo


def _build_multi_stats(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_multi_stats AS "
        "WITH ec AS (SELECT cluster_id, COUNT(*)::BIGINT AS n_edges FROM _fused_active_edges GROUP BY cluster_id) "
        "SELECT s.cluster_id, s.cluster_size, COALESCE(ec.n_edges, 0)::BIGINT AS n_edges, "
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
        mp_sel = (
            "LEAST(1.0, GREATEST(0.0, COALESCE(e.match_probability, 1.0 / (1.0 + POW(2.0, -COALESCE(e.match_weight, 0.0))))))"
            if "match_probability" in {c.lower() for c in edge_cols}
            else "1.0 / (1.0 + POW(2.0, -COALESCE(e.match_weight, 0.0)))"
        )
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_active_edges AS WITH src_edges AS ({edge_sql}), prep AS (SELECT {raw_l} AS uid_l, {raw_r} AS uid_r, COALESCE(e.match_weight, 0.0) AS match_weight, {mp_sel}::DOUBLE AS match_probability FROM src_edges e) "  # noqa: S608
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
        topo_by_cid = _compute_ktruss_and_maxst_by_cluster(con)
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
