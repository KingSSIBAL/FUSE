"""Clustering runner, graph metrics (P-06, A-06), Extended B-Cubed & truth evaluation (P-12, S-02, A-05)."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import shutil
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sqlalchemy import select, text

from fused_engine import sqlutil as su
from fused_engine.splink_layer import cluster as sc
from fused_engine.splink_layer.training import compute_splink_pairwise_truth_space, extract_truth_space_metrics_at_threshold
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import LabelSet, ModelVersion, ReviewRound, canonical_model_version_id

from .correlation import cluster_correlation_leiden
from .incremental import _canon_src_sql, _check_con_cancelled, _configured_source_canon_map, _lower_pfx, _normalize_uid_col_sql, _qualify_uid_sql, _should_mount_active_clusters, _strip_src_pfx, _table_exists
from .incremental import _model_version_variants as _model_version_variants
from .incremental import match_incremental_subgraph as match_incremental_subgraph
from .incremental import persist_incremental_results as persist_incremental_results
from .incremental import rollback_incremental_staging as rollback_incremental_staging

if TYPE_CHECKING:
    import duckdb

    from fused_engine.schemas import JobContext
    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)
TRUTH_PAIR_CAP, HAIRBALL_NODE_LIMIT, HAIRBALL_EDGE_LIMIT = 50_000_000, 500, 5000
PLACEHOLDER_TRUTH_VALUES: tuple[str, ...] = ("", "null", "none", "unknown", "na", "n/a", "nan", "-", "--", "-1", "999999", "999999999", "missing", "unassigned")


@dataclass
class ClusterSummary:
    output_table: str
    total_clusters: int = 0
    singletons: int = 0
    multi_record_clusters: int = 0
    max_cluster_size: int = 0
    total_records: int = 0
    method: str = "connected_components"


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_explicit_single_dedupe(cfg: Mapping[str, Any] | None) -> bool:
    if not cfg:
        return False
    link_mode = su.normalize_link_mode(cfg.get("link_mode"))
    sources = [s for s in (cfg.get("sources") or ()) if not (isinstance(s, Mapping) and s.get("incremental_delta"))]
    return link_mode in ("dedupe", "dedupe_only") and len(sources) == 1


def _strip_pfx_uid_sql(col_expr: str, source_canon_map: Mapping[str, str] | None = None, *, lower_pfx: bool = False) -> str:
    u_str = f"CAST({col_expr} AS VARCHAR)"
    pfx, rest = f"split_part({u_str}, ':', 1)", f"substr({u_str}, strpos({u_str}, ':') + 1)"
    c_pfx = _canon_src_sql(pfx, source_canon_map)
    out_pfx = f"LOWER({c_pfx})" if lower_pfx else c_pfx
    return f"CASE WHEN strpos({u_str}, ':') > 0 THEN ({out_pfx} || ':' || {rest}) ELSE {u_str} END"


def _extra_known_sources(con: duckdb.DuckDBPyConnection, cfg: Mapping[str, Any] | None) -> tuple[list[str], bool]:
    srcs_cfg = [s for s in ((cfg or {}).get("sources") or ()) if isinstance(s, Mapping)]
    explicit_dedupe = bool(cfg and su.normalize_link_mode(cfg.get("link_mode"), default="") in ("dedupe", "dedupe_only"))
    active_srcs = srcs_cfg[:1] if explicit_dedupe else srcs_cfg
    out: list[str] = []
    for s in active_srcs:
        for k in ("name", "alias", "table"):
            if isinstance(v := s.get(k), str) and v.strip():
                out.append(_strip_src_pfx(v.strip()))
    tbl_srcs: set[str] = set()
    if not active_srcs:
        with contextlib.suppress(Exception):
            rows = con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' AND (STARTS_WITH(LOWER(table_name), 'norm_') OR STARTS_WITH(LOWER(table_name), 'src_'))").fetchall()
            tbl_srcs = {_strip_src_pfx(str(t)) for (t,) in rows if t}
            out.extend(sorted(tbl_srcs))
    deduped = list(dict.fromkeys(x for x in out if x))
    is_ms = not explicit_dedupe and (len(active_srcs) > 1 or len(tbl_srcs) > 1)
    if is_ms and "delta" not in {x.lower() for x in deduped}:
        deduped.append("delta")
    return deduped, is_ms


def _clusters_fully_source_prefixed(con: duckdb.DuckDBPyConnection, c_ident: str, q_uid: str, srcs_cte_sql: str, cfg: Mapping[str, Any] | None = None) -> bool:
    if con.execute(f"SELECT 1 FROM {c_ident} WHERE strpos(CAST({q_uid} AS VARCHAR), ':') > 0 LIMIT 1").fetchone() is None:  # noqa: S608
        return False
    src_canon_map = _configured_source_canon_map(cfg)
    u_expr = f"CAST(c.{q_uid} AS VARCHAR)"
    c_u_pfx = _canon_src_sql(f"split_part({u_expr}, ':', 1)", src_canon_map)
    c_s = _canon_src_sql("s.s", src_canon_map)
    pred = f"strpos({u_expr}, ':') > 0 AND LOWER({c_u_pfx}) = LOWER({c_s})"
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
    h_rows = con.execute(f"WITH sizes AS (SELECT cluster_id, COUNT(DISTINCT unique_id) AS sz FROM {su.escape_identifier(tbl_name)} GROUP BY cluster_id) SELECT sz, COUNT(*)::INT FROM sizes GROUP BY sz ORDER BY sz").fetchall()  # noqa: S608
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


def _truth_cardinality_query_sql(t_ident: str, resolved: str, cols: Mapping[str, str], *, is_link_only: bool) -> str | None:
    clean_cid = clean_truth_expr(su.escape_identifier(resolved))
    if not is_link_only:
        return (
            f"WITH cc AS (SELECT {clean_cid} AS cid, COUNT(*)::HUGEINT AS n_c FROM {t_ident} GROUP BY cid) SELECT COALESCE(SUM((n_c * (n_c - 1)) // 2), 0)::HUGEINT, COALESCE(MAX(n_c), 0)::HUGEINT FROM cc WHERE cid IS NOT NULL AND n_c >= 2"  # noqa: S608
        )
    if "source_dataset" not in cols:
        return None
    q_src = su.escape_identifier(cols["source_dataset"])
    c_src = f"LOWER({_canon_src_sql(q_src)})"
    return (
        f"WITH cs AS (SELECT {clean_cid} AS cid, {c_src} AS s, COUNT(*)::HUGEINT AS n_cs FROM {t_ident} WHERE {q_src} IS NOT NULL GROUP BY 1, 2), "  # noqa: S608
        "cc AS (SELECT cid, SUM(n_cs)::HUGEINT AS n_c, ((SUM(n_cs)::HUGEINT * SUM(n_cs)::HUGEINT - SUM(n_cs * n_cs)::HUGEINT) // 2) AS p_c FROM cs WHERE cid IS NOT NULL GROUP BY cid) "
        "SELECT COALESCE(SUM(p_c), 0)::HUGEINT, COALESCE(MAX(n_c), 0)::HUGEINT FROM cc WHERE n_c >= 2"
    )


def verify_truth_cluster_cardinality(con: duckdb.DuckDBPyConnection, table_name: str, truth_col: str = "__fuse_truth_cluster", max_pairs: int = TRUTH_PAIR_CAP, *, link_type: str | None = None) -> int:
    t_ident = su.escape_identifier(table_name.strip('"'))
    cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {t_ident}").fetchall()}
    resolved = cols.get("__fuse_truth_cluster", cols.get("cluster", truth_col)) if truth_col == "__fuse_truth_cluster" else cols.get(truth_col.lower(), truth_col)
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


def _has_native_src_colon_pks(con: duckdb.DuckDBPyConnection, tbl_ident: str, q_uid: str, q_src: str, src_canon_map: Mapping[str, str] | None = None, *, peer_ident: str | None = None, q_peer_uid: str | None = None) -> bool:
    u_str = f"CAST({q_uid} AS VARCHAR)"
    c_src = f"LOWER({_canon_src_sql(q_src, src_canon_map)})"
    pfx_sql = f"split_part({u_str}, ':', 1)"
    c_pfx = f"LOWER({_canon_src_sql(pfx_sql, src_canon_map)})"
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
        prow = con.execute(f"SELECT 1 FROM {peer_ident} WHERE strpos({pu}, ':') > 0 AND strpos({pr}, ':') > 0 AND LOWER({_canon_src_sql(p1, src_canon_map)}) = LOWER({_canon_src_sql(p2, src_canon_map)}) LIMIT 1").fetchone()  # noqa: S608
        if prow is not None:
            return True
    return False


def _preferred_pair_uid(cfg: Mapping[str, Any] | None) -> str | None:
    if not isinstance(cfg, Mapping):
        return None
    uids = {u.strip() for s in (cfg.get("sources") or ()) if isinstance(s, Mapping) and isinstance(u := s.get("unique_id_col"), str) and u.strip()}
    if len(uids) == 1:
        return next(iter(uids))
    top = cfg.get("unique_id_column_name")
    return top.strip() if isinstance(top, str) and top.strip() else None


def _pairwise_norm_scored_sql(scored_table: str, s_cols: Sequence[str], sl: str, sr: str, src_l: str, src_r: str, t_srcs_sql: str, src_canon_map: Mapping[str, str] | None, *, strip_same_src_pfx: bool = True) -> str:
    q_sl, q_sr = su.escape_identifier(src_l), su.escape_identifier(src_r)
    q_ul, q_ur = su.escape_identifier(sl), su.escape_identifier(sr)
    repl = {
        src_l.lower(): f"LOWER({_canon_src_sql(q_sl, src_canon_map)}) AS {q_sl}",
        src_r.lower(): f"LOWER({_canon_src_sql(q_sr, src_canon_map)}) AS {q_sr}",
        sl.lower(): f"{_qualify_uid_sql(q_ul, q_sl, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_same_src_pfx)} AS {q_ul}",
        sr.lower(): f"{_qualify_uid_sql(q_ur, q_sr, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_same_src_pfx)} AS {q_ur}",
    }
    cols_sql = ", ".join(repl.get(c.lower(), su.escape_identifier(c)) for c in s_cols)
    return f"SELECT {cols_sql} FROM {su.escape_identifier(scored_table)} WHERE LOWER({_canon_src_sql(q_sl, src_canon_map)}) IN ({t_srcs_sql}) AND LOWER({_canon_src_sql(q_sr, src_canon_map)}) IN ({t_srcs_sql})"  # noqa: S608


def compute_pairwise_truth_space(con: duckdb.DuckDBPyConnection, scored_table: str, truth_table: str, truth_col: str = "cluster", link_type: str | None = None, cfg: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    eff_lt = link_type
    if eff_lt is None and isinstance(cfg, Mapping) and cfg.get("link_mode"):
        eff_lt = su.resolve_link_type(dict(cfg), max(1, len(su.resolve_input_tables(con, cfg)) or len(cfg.get("sources") or ()) or 2))
    verify_truth_cluster_cardinality(con, truth_table, truth_col, link_type=eff_lt)
    t_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {su.escape_identifier(truth_table)}").fetchall()}
    s_cols = [str(r[0]) for r in con.execute(f"DESCRIBE {su.escape_identifier(scored_table)}").fetchall()]
    pref_uid = _preferred_pair_uid(cfg)
    sl = su.resolve_pair_id_col(s_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l"
    sr = su.resolve_pair_id_col(s_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r"
    s_base = sl[:-2] if sl.lower().endswith("_l") and sr.lower().endswith("_r") and sl[:-2].lower() == sr[:-2].lower() else None
    t_uid: str = (t_cols.get(s_base.lower()) if s_base else None) or su.resolve_unique_id_col(con, truth_table, cfg=cfg)
    r_col = t_cols.get(truth_col.lower(), t_cols.get("cluster", truth_col))
    clean_sql, s_lmap = clean_truth_expr(su.escape_identifier(r_col)), {c.lower(): c for c in s_cols}
    tmp_tv: str | None = None
    tmp_sv: str | None = None
    target_scored, target_truth, target_uid = scored_table, truth_table, t_uid
    src_canon_map = _configured_source_canon_map(cfg)
    single_dedupe = _is_explicit_single_dedupe(cfg)
    use_src_norm = "source_dataset" in t_cols and {"source_dataset_l", "source_dataset_r"} <= set(s_lmap) and not single_dedupe
    need_remap = bool(s_base and s_base.lower() not in t_cols and f"{t_uid.lower()}_l" not in s_lmap and s_base.lower() != r_col.lower())
    strip_pfx = True
    if use_src_norm:
        strip_pfx = not _has_native_src_colon_pks(con, su.escape_identifier(truth_table), su.escape_identifier(t_uid), su.escape_identifier(t_cols["source_dataset"]), src_canon_map)
    try:
        if use_src_norm:
            tmp_sv = f"_fused_truth_sc_{uuid.uuid4().hex[:8]}"
            q_tsrc = su.escape_identifier(t_cols["source_dataset"])
            t_srcs_sql = f"SELECT DISTINCT LOWER({_canon_src_sql(q_tsrc, src_canon_map)}) FROM {su.escape_identifier(truth_table)} WHERE {q_tsrc} IS NOT NULL"  # noqa: S608
            sc_sql = _pairwise_norm_scored_sql(scored_table, s_cols, sl, sr, s_lmap["source_dataset_l"], s_lmap["source_dataset_r"], t_srcs_sql, src_canon_map, strip_same_src_pfx=strip_pfx)
            con.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(tmp_sv)} AS {sc_sql}")
            target_scored = tmp_sv
        if need_remap or use_src_norm:
            tmp_tv = f"_fused_truth_uid_{uuid.uuid4().hex[:8]}"
            target_uid = str(s_base) if need_remap else t_uid
            q_tu = su.escape_identifier(t_uid)
            if use_src_norm:
                q_tsrc = su.escape_identifier(t_cols["source_dataset"])
                src_sel = f"LOWER({_canon_src_sql(q_tsrc, src_canon_map)}) AS {q_tsrc}, "
                u_sel = f"{_qualify_uid_sql(q_tu, q_tsrc, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_pfx)} AS {su.escape_identifier(target_uid)}"
            else:
                src_sel = f"{su.escape_identifier(t_cols['source_dataset'])}, " if "source_dataset" in t_cols else ""
                u_sel = f"{q_tu} AS {su.escape_identifier(target_uid)}"
            r_sel = f", {su.escape_identifier(r_col)}" if r_col.lower() != target_uid.lower() else ""
            con.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(tmp_tv)} AS SELECT {src_sel}{u_sel}{r_sel} FROM {su.escape_identifier(truth_table)}")  # noqa: S608
            target_truth = tmp_tv
        return compute_splink_pairwise_truth_space(con=con, scored_table=target_scored, truth_table=target_truth, uid_col=target_uid, clean_truth_sql=clean_sql, link_type=eff_lt, single_dedupe=single_dedupe)
    finally:
        su.drop_rel(con, tmp_sv)
        su.drop_rel(con, tmp_tv)


def compute_pairwise_truth_metrics(
    con: duckdb.DuckDBPyConnection, scored_table: str, truth_table: str, truth_col: str = "cluster", threshold_weight: float | None = 0.0, link_type: str | None = None, cfg: Mapping[str, Any] | None = None
) -> dict[str, float]:
    recs = compute_pairwise_truth_space(con=con, scored_table=scored_table, truth_table=truth_table, truth_col=truth_col, link_type=link_type, cfg=cfg)
    return extract_truth_space_metrics_at_threshold(recs, threshold_weight=threshold_weight)


def _bcubed_join_and_uid_sql(
    con: duckdb.DuckDBPyConnection, c_id: str, t_id: str, c_cols: Mapping[str, str], t_cols: Mapping[str, str], q_cu: str, q_tu: str, src_canon_map: Mapping[str, str], cfg: Mapping[str, Any] | None
) -> tuple[str, str, str]:
    if "source_dataset" in c_cols and "source_dataset" in t_cols:
        q_cs = su.escape_identifier(c_cols["source_dataset"])
        q_ts = su.escape_identifier(t_cols["source_dataset"])
        strip_both = not (_has_native_src_colon_pks(con, t_id, q_tu, q_ts, src_canon_map) or _has_native_src_colon_pks(con, c_id, q_cu, q_cs, src_canon_map))
        c_qual = _qualify_uid_sql(f"c.{q_cu}", f"c.{q_cs}", src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_both)
        t_qual = _qualify_uid_sql(f"t.{q_tu}", f"t.{q_ts}", src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_both)
        join_cond = f"{c_qual} = {t_qual} AND LOWER({_canon_src_sql(f'c.{q_cs}', src_canon_map)}) = LOWER({_canon_src_sql(f't.{q_ts}', src_canon_map)})"
        return join_cond, t_qual, c_qual
    if "source_dataset" in t_cols:
        q_ts = su.escape_identifier(t_cols["source_dataset"])
        t_src_ref = f"t.{q_ts}"
        if not _is_explicit_single_dedupe(cfg):
            t_srcs = f"SELECT DISTINCT LOWER({_canon_src_sql(q_ts, src_canon_map)}) AS s FROM {t_id} WHERE {q_ts} IS NOT NULL"  # noqa: S608
            if _clusters_fully_source_prefixed(con, c_id, q_cu, t_srcs, cfg=cfg):
                strip_t = not _has_native_src_colon_pks(con, t_id, q_tu, q_ts, src_canon_map, peer_ident=c_id, q_peer_uid=q_cu)
                ncu = _strip_pfx_uid_sql(f"c.{q_cu}", src_canon_map, lower_pfx=True)
                ntu = _qualify_uid_sql(f"t.{q_tu}", t_src_ref, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_t)
                return f"{ncu} = {ntu}", ntu, ncu
        uid_expr = f"CASE WHEN {t_src_ref} IS NULL OR TRIM(CAST({t_src_ref} AS VARCHAR)) = '' THEN CAST(t.{q_tu} AS VARCHAR) ELSE (LOWER({_canon_src_sql(t_src_ref, src_canon_map)}) || ':' || CAST(t.{q_tu} AS VARCHAR)) END"
        return f"CAST(c.{q_cu} AS VARCHAR) = CAST(t.{q_tu} AS VARCHAR)", uid_expr, f"CAST(c.{q_cu} AS VARCHAR)"
    return f"CAST(c.{q_cu} AS VARCHAR) = CAST(t.{q_tu} AS VARCHAR)", f"CAST(t.{q_tu} AS VARCHAR)", f"CAST(c.{q_cu} AS VARCHAR)"


def compute_bcubed_metrics(con: duckdb.DuckDBPyConnection, clustered_table: str, truth_table: str, truth_col: str = "cluster", cfg: Mapping[str, Any] | None = None, *, link_type: str | None = None) -> dict[str, float]:
    c_id = su.escape_identifier(clustered_table)
    t_id = su.escape_identifier(truth_table)
    c_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {c_id}").fetchall()}
    t_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {t_id}").fetchall()}
    q_cu = su.escape_identifier(c_cols.get("unique_id", c_cols.get("id", "unique_id")))
    q_tu = su.escape_identifier(su.resolve_unique_id_col(con, truth_table, cfg=cfg))
    clean_sql = clean_truth_expr(f"t.{su.escape_identifier(t_cols.get(truth_col.lower(), t_cols.get('cluster', truth_col)))}")
    src_canon_map = _configured_source_canon_map(cfg)
    join_cond, uid_expr, c_uid_expr = _bcubed_join_and_uid_sql(con, c_id, t_id, c_cols, t_cols, q_cu, q_tu, src_canon_map, cfg)
    eff_lt = su.normalize_link_mode(link_type or (cfg.get("link_mode") if isinstance(cfg, Mapping) else None), default="")
    scope_dedupe = "source_dataset" in t_cols and not _is_explicit_single_dedupe(cfg) and eff_lt in ("dedupe", "dedupe_only")
    src_scope_expr = f"COALESCE(LOWER({_canon_src_sql(f't.{su.escape_identifier(t_cols["source_dataset"])}', src_canon_map)}), '')" if scope_dedupe else "''"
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
        raise ValueError(f"BCUBED_INVALID_UIDS: B-Cubed metrics require non-null, unique effective UIDs; found {int(row[2])} invalid UID group(s) across clustered and truth tables.")
    b3_p, b3_r = (float(row[0] or 0.0), float(row[1] or 0.0)) if row else (0.0, 0.0)
    return {"b3_precision": round(b3_p, 6), "b3_recall": round(b3_r, 6), "b3_f1": round((2.0 * b3_p * b3_r / (b3_p + b3_r)) if (b3_p + b3_r) > 0.0 else 0.0, 6)}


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


def _resolve_all_truth_entries(con: Any, store: ProjectStore, truth_col: str | None = None, cfg: Mapping[str, Any] | None = None) -> list[tuple[str, str, str, str]]:  # noqa: C901  # ponytail: split when next touched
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
        uid_col, lower_map = su.resolve_unique_id_col(con, tbl_name, cfg=eff_cfg, source_name=canon_src), {c.lower(): c for c in cols}
        t_cand = cfg_t or root_t
        if t_cand and str(t_cand).lower() in lower_map:
            res.append((canon_src, tbl_name, uid_col, lower_map[str(t_cand).lower()]))
        elif hit := next((lower_map[c] for c in su.TRUTH_COL_CANDIDATES if c in lower_map), None):
            res.append((canon_src, tbl_name, uid_col, hit))
    return res


def resolve_all_truth_tables(con: Any, store: ProjectStore, truth_col: str | None = None, cfg: Mapping[str, Any] | None = None) -> list[tuple[str, str, str]]:
    return [(tbl, uid_c, t_c) for _, tbl, uid_c, t_c in _resolve_all_truth_entries(con, store, truth_col=truth_col, cfg=cfg)]


def _shared_multi_truth_col(all_entries: Sequence[tuple[str, str, str, str]]) -> str:
    if len(all_entries) > 1 and len({t.lower() for *_, t in all_entries}) == 1:
        cand = all_entries[0][3]
        if cand.lower() not in ("unique_id", "source_dataset"):
            return cand
    return "cluster"


def resolve_truth_table_and_col(con: Any, store: ProjectStore, truth_col: str | None = None, cfg: Mapping[str, Any] | None = None) -> tuple[str, str, str] | None:
    eff_cfg = cfg if cfg is not None else store.read_config()
    if not (all_entries := _resolve_all_truth_entries(con, store, truth_col=truth_col, cfg=eff_cfg)):
        return None
    is_active_ms = len(_resolve_cfg_input_tables(con, eff_cfg)) > 1 and not _is_explicit_single_dedupe(eff_cfg)
    if len(all_entries) == 1 and not is_active_ms:
        _, tbl, uid_c, t_c = all_entries[0]
        return (tbl, uid_c, t_c)
    out_tc = _shared_multi_truth_col(all_entries)
    q_tc = su.escape_identifier(out_tc)
    parts = [f"SELECT {su.sql_str(src)} AS source_dataset, CAST({su.escape_identifier(u)} AS VARCHAR) AS unique_id, {su.escape_identifier(t)} AS {q_tc} FROM {su.escape_identifier(tbl)}" for src, tbl, u, t in all_entries]  # noqa: S608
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


def _resolve_edge_source(con: duckdb.DuckDBPyConnection, scored_dir: Path | Sequence[Path | str] | str | None = None, scored_table: str | None = None) -> tuple[str | None, list[Path]]:
    cand = scored_table.strip('"') if scored_table else (scored_dir.strip('"') if isinstance(scored_dir, str) and not scored_dir.endswith(".parquet") and "/" not in scored_dir and "\\" not in scored_dir else None)
    if cand and su.table_exists(con, cand):
        return su.project_select_sql(con, cand, is_table=True), []
    items: Sequence[Path | str] = [scored_dir] if isinstance(scored_dir, (str, Path)) else (scored_dir if isinstance(scored_dir, Sequence) else ())
    if p_paths := _valid_parquet_paths(items):
        return su.project_select_sql(con, f"read_parquet([{', '.join(su.sql_str(p) for p in p_paths)}], union_by_name=true)", is_table=False), p_paths
    return (su.project_select_sql(con, "scored_pairs", is_table=True), []) if su.table_exists(con, "scored_pairs") else (None, [])


def _format_suspicious_item(cid: Any, s: int, dens: float, is_hb: bool, c_br: list[tuple[Any, Any]], hb_limit: int, hb_edge_limit: int | None = None) -> dict[str, Any]:
    ed_lim = hb_edge_limit if hb_edge_limit is not None else max(HAIRBALL_EDGE_LIMIT, hb_limit * 10)
    checks = ((is_hb, f"Oversized hairball (> {hb_limit} nodes or > {ed_lim} edges)"), (bool(c_br) and s >= 3, "Critical bridge edge detected"), (dens < 0.5 and s >= 3, "Low internal density"), (s > 20, "Large cluster size"))
    return {"cluster_id": cid, "size": s, "density": round(dens, 4), "reason": "; ".join(r for cond, r in checks if cond), "bridge_edges": c_br, "is_oversized_hairball": is_hb}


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


def _prepare_gm_candidates(con: duckdb.DuckDBPyConnection, c_ident: str, m_uid: str, min_gm_sz: int, hb_limit: int, *, inc_cent: bool) -> tuple[bool, dict[Any, float]]:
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
        con.execute(f"CREATE OR REPLACE TEMP TABLE _fused_gm_cands AS SELECT cluster_id FROM _fused_multi_stats WHERE {elig_where}")  # noqa: S608
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _fused_multi_clusters AS SELECT DISTINCT {m_uid}, cluster_id FROM {c_ident} WHERE cluster_id IN (SELECT cluster_id FROM _fused_gm_cands); "  # noqa: S608
        "CREATE OR REPLACE TEMP TABLE _fused_active_edges_filtered AS SELECT unique_id_l, unique_id_r, match_weight, match_probability, cluster_id FROM _fused_active_edges WHERE cluster_id IN (SELECT cluster_id FROM _fused_gm_cands);"
    )
    return True, clique_nc


def _query_suspicious_and_density(con: duckdb.DuckDBPyConnection, bridges: list[tuple[Any, Any]], singletons: int, total_clusters: int, hairball_node_cutoff: int = HAIRBALL_NODE_LIMIT) -> tuple[list[dict[str, Any]], dict[str, float]]:
    sum_d, min_d, max_d = con.execute("SELECT COALESCE(SUM(density), 0.0), MIN(density), MAX(density) FROM _fused_multi_stats").fetchone() or (0.0, None, None)
    min_pool = min(float(min_d), 1.0) if (min_d is not None and singletons > 0) else (float(min_d) if min_d is not None else 1.0)
    max_pool = max(float(max_d), 1.0) if (max_d is not None and singletons > 0) else (float(max_d) if max_d is not None else 1.0)
    dens_sum = {"mean_density": round((float(sum_d) + float(singletons)) / max(total_clusters, 1), 4), "min_density": round(min_pool, 4), "max_density": round(max_pool, 4)}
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
    susp = [_format_suspicious_item(cid, int(sz), float(dens), bool(is_hb), bridges_by_cid.get(cid) or bridges_by_cid.get(str(cid), []), hairball_node_cutoff) for cid, sz, dens, is_hb, _ in susp_rows]
    return susp, dens_sum


def _graph_metrics_uid_exprs(
    con: duckdb.DuckDBPyConnection, c_ident: str, c_uid: str, q_c_uid: str, c_cols: set[str], edge_sql: str, edge_cols: list[str], q_el: str, q_er: str, src_canon_map: Mapping[str, str], cfg: Mapping[str, Any] | None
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
            f"SELECT DISTINCT {_canon_src_sql('source_dataset_l', src_canon_map)} AS s FROM ({edge_sql}) WHERE source_dataset_l IS NOT NULL "  # noqa: S608
            f"UNION SELECT DISTINCT {_canon_src_sql('source_dataset_r', src_canon_map)} AS s FROM ({edge_sql}) WHERE source_dataset_r IS NOT NULL"
        )
        qualify_edges = bool(has_ms and not _is_explicit_single_dedupe(cfg) and _clusters_fully_source_prefixed(con, c_ident, q_c_uid, edge_srcs, cfg=cfg))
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
    raw_l, raw_r = (_qualify_uid_sql(f"e.{q_el}", "e.source_dataset_l", src_canon_map, lower_pfx=True), _qualify_uid_sql(f"e.{q_er}", "e.source_dataset_r", src_canon_map, lower_pfx=True)) if qualify_edges else (f"e.{q_el}", f"e.{q_er}")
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
    if not su.table_exists(con, clusters_table) or not (tot_row := con.execute(f"SELECT COUNT(*) FROM {c_ident}").fetchone()) or int(tot_row[0]) == 0:  # noqa: S608
        return GraphMetricsSummary(truth_col=truth_col, hairball_node_cutoff=hb_limit)
    c_cols_map = {c.lower(): c for c in su.describe_cols(con, clusters_table)}
    c_cols = set(c_cols_map)
    c_uid = c_cols_map.get("unique_id") or c_cols_map.get("id") or "unique_id"
    q_c_uid = su.escape_identifier(c_uid)
    src_canon_map = _configured_source_canon_map(cfg)
    sz_expr = f"COUNT(DISTINCT {_qualify_uid_sql(q_c_uid, 'source_dataset', src_canon_map, lower_pfx=True)})::INT" if "source_dataset" in c_cols else f"COUNT(DISTINCT {q_c_uid})::INT"
    try:
        con.execute(f"CREATE OR REPLACE TEMP TABLE _fused_cluster_sizes AS SELECT cluster_id, {sz_expr} AS cluster_size FROM {c_ident} GROUP BY cluster_id")  # noqa: S608
        if not (hist_rows := con.execute("SELECT cluster_size, COUNT(*)::INT FROM _fused_cluster_sizes GROUP BY cluster_size ORDER BY cluster_size").fetchall()):
            return GraphMetricsSummary(truth_col=truth_col, hairball_node_cutoff=hb_limit)
        tot_cl, sng = sum(int(cnt) for _, cnt in hist_rows), sum(int(cnt) for sz, cnt in hist_rows if sz == 1)
        multi_cl, max_sz, sz_hist = tot_cl - sng, max(int(sz) for sz, _ in hist_rows), {str(sz): int(cnt) for sz, cnt in hist_rows}
        edge_sql, _ = _resolve_edge_source(con, scored_dir, scored_table)
        inc_cent = int(tot_row[0]) <= 10_000
        if edge_sql is None or multi_cl == 0:
            nc_uid = _qualify_uid_sql(q_c_uid, "source_dataset", src_canon_map) if "source_dataset" in c_cols else q_c_uid
            nc = {u: 1.0 for (u,) in con.execute(f"SELECT {nc_uid} FROM {c_ident}").fetchall()} if inc_cent else {}  # noqa: S608
            q_lg = f"SELECT cluster_id, cluster_size FROM _fused_cluster_sizes WHERE cluster_size > 20 OR cluster_size > {hb_limit} ORDER BY cluster_size DESC, CAST(cluster_id AS VARCHAR) ASC LIMIT 100"  # noqa: S608
            lg_rows = con.execute(q_lg).fetchall() if multi_cl > 0 else []
            susp = [_format_suspicious_item(cid, int(s), 1.0, int(s) > hb_limit, [], hb_limit) for cid, s in lg_rows]
            return GraphMetricsSummary(tot_cl, sng, multi_cl, max_sz, sz_hist, {"mean_density": 1.0, "min_density": 1.0, "max_density": 1.0}, nc, [], susp, truth_col=truth_col, hairball_node_cutoff=hb_limit)
        edge_cols: list[str] = []
        with contextlib.suppress(Exception):
            edge_cols = [str(c[0]) for c in con.execute(f"DESCRIBE ({edge_sql})").fetchall()]
        pref_uid = _preferred_pair_uid(cfg)
        q_el = su.escape_identifier(su.resolve_pair_id_col(edge_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l")
        q_er = su.escape_identifier(su.resolve_pair_id_col(edge_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r")
        raw_l, raw_r, cl_l_cmp, cl_r_cmp, cl_l_uid, cl_r_uid, m_uid = _graph_metrics_uid_exprs(con, c_ident, c_uid, q_c_uid, c_cols, edge_sql, edge_cols, q_el, q_er, src_canon_map, cfg)
        min_gm_sz = 2 if inc_cent else 3
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_active_edges AS WITH src_edges AS ({edge_sql}), prep AS (SELECT {raw_l} AS uid_l, {raw_r} AS uid_r, COALESCE(e.match_weight, 0.0) AS match_weight FROM src_edges e) "  # noqa: S608
            f"SELECT CASE WHEN CAST({cl_l_uid} AS VARCHAR) <= CAST({cl_r_uid} AS VARCHAR) THEN {cl_l_uid} ELSE {cl_r_uid} END AS unique_id_l, CASE WHEN CAST({cl_l_uid} AS VARCHAR) <= CAST({cl_r_uid} AS VARCHAR) THEN {cl_r_uid} ELSE {cl_l_uid} END AS unique_id_r, "
            f"MAX(p.match_weight) AS match_weight, 1.0::DOUBLE AS match_probability, cl.cluster_id AS cluster_id FROM prep p JOIN {c_ident} cl ON CAST(p.uid_l AS VARCHAR) = {cl_l_cmp} JOIN {c_ident} cr ON CAST(p.uid_r AS VARCHAR) = {cl_r_cmp} "
            f"WHERE p.match_weight >= {float(threshold_match_weight)} AND CAST(p.uid_l AS VARCHAR) != CAST(p.uid_r AS VARCHAR) AND cl.cluster_id = cr.cluster_id GROUP BY 1, 2, 5;"
        )
        _build_multi_stats(con)
        has_cands, clique_nc = _prepare_gm_candidates(con, c_ident, m_uid, min_gm_sz, hb_limit, inc_cent=inc_cent)
        if has_cands:
            nc, bridges, _ = sc.compute_splink_graph_metrics(
                con=con, clusters_table="_fused_multi_clusters", edges_table="_fused_active_edges_filtered", include_node_centrality=inc_cent, include_cluster_density=False, hairball_node_cutoff=hb_limit
            )
            if clique_nc:
                nc = {**clique_nc, **nc}
        else:
            nc, bridges = clique_nc, []
        susp, dens_sum = _query_suspicious_and_density(con, bridges, sng, tot_cl, hairball_node_cutoff=hb_limit)
        return GraphMetricsSummary(tot_cl, sng, multi_cl, max_sz, sz_hist, dens_sum, nc, bridges, susp, truth_col=truth_col, hairball_node_cutoff=hb_limit)
    finally:
        for t in ("_fused_cluster_sizes", "_fused_multi_clusters", "_fused_active_edges", "_fused_active_edges_filtered", "_fused_multi_stats", "_fused_gm_cands"):
            su.drop_rel(con, t)


def _discover_entity_input_tables(con: duckdb.DuckDBPyConnection, input_tables: Sequence[str] | str | None, ctx: JobContext | None = None, cfg: Mapping[str, Any] | None = None) -> list[str]:
    eff_cfg: Any = cfg if cfg is not None else (ctx.store.read_config() if (ctx is not None and hasattr(ctx.store, "read_config")) else {"link_mode": "link_and_dedupe"})
    raw = ([input_tables] if isinstance(input_tables, str) else list(input_tables)) if input_tables is not None else list(_resolve_cfg_input_tables(con, eff_cfg).values())
    out: list[str] = []
    for t_name in raw:
        with contextlib.suppress(Exception):
            cols = {c.lower() for c in su.describe_cols(con, t_name)}
            if not ({"unique_id_l", "unique_id_r"} <= cols or {"src", "dst"} <= cols):
                out.append(t_name)
    return out


def _resolve_edges_cache_key(p_paths: list[Path], ctx: JobContext | None) -> tuple[Path | None, str, str]:
    cache_dir = ctx.store.project_dir / "cache" if (ctx is not None and not getattr(ctx.store, "in_memory", True)) else None
    raw_v = str((ctx.params or {}).get("model_version") or "") if ctx is not None else ""
    v_tag = (raw_v if raw_v.startswith("v") else f"v{raw_v}") if raw_v else "v0001"
    parts = p_paths[0].parts
    for idx in range(len(parts) - 2):
        if parts[idx] == "pairs" and parts[idx + 2] == "scored":
            b_hash = (str((ctx.params or {}).get("blocking_hash") or "") if ctx is not None else "") or parts[idx + 1]
            cache_dir = cache_dir or (Path(*parts[:idx]) / "cache" if idx >= 1 else None)
            if v_sub := next((pt for pt in parts[idx + 3 : -1] if pt.startswith("v") and pt[1:].isascii() and pt[1:].isdigit()), None):
                v_tag = v_sub
            return cache_dir, b_hash, v_tag
    return cache_dir, hashlib.sha256(",".join(p.as_posix() for p in p_paths).encode()).hexdigest()[:16], v_tag


def _maybe_cache_edges_above_min(con: duckdb.DuckDBPyConnection, edge_sql: str, p_paths: list[Path], threshold_match_weight: float, ctx: JobContext | None) -> str:
    if not p_paths or float(threshold_match_weight) < -2.0:
        return edge_sql
    cache_dir, b_hash, v_tag = _resolve_edges_cache_key(p_paths, ctx)
    src_mtime = max((p.stat().st_mtime for p in p_paths if p.exists()), default=0.0)
    try:
        if cache_dir is not None and src_mtime > 0.0:
            ec = cache_dir / f"edges_{b_hash}_{v_tag}_above_min.parquet"
            if not ec.is_file() or ec.stat().st_mtime < src_mtime:
                su.copy_parquet_atomic(con, f"{edge_sql} WHERE COALESCE(match_weight, 0.0) >= -2.0", ec)
            return su.project_select_sql(con, f"read_parquet({su.sql_str(ec)})", is_table=False)
    except Exception as exc:
        if type(exc).__name__ in ("JobCancelledException", "InterruptException") or (ctx is not None and ctx.is_cancelled()):
            raise
    return edge_sql


def _clustering_source_canon_map(con: duckdb.DuckDBPyConnection, cand_tbls: Sequence[str], cfg: Mapping[str, Any] | None) -> tuple[dict[str, str], dict[str, str]]:
    tbl_src_map = {tbl.lower(): src for src, tbl in _resolve_cfg_input_tables(con, cfg).items() if tbl}
    eff_canon: dict[str, str] = {}
    for tbl in cand_tbls:
        if not tbl:
            continue
        raw_src = _strip_src_pfx(tbl_src_map.get(tbl.lower()) or tbl)
        eff_canon[raw_src.lower()] = raw_src
        eff_canon[_strip_src_pfx(tbl).lower()] = raw_src
    eff_canon.update(_configured_source_canon_map(cfg))
    return tbl_src_map, eff_canon


def _build_all_nodes_sql(con: duckdb.DuckDBPyConnection, cand_tbls: list[str], edge_sql: str | None, cfg: Mapping[str, Any] | None = None) -> tuple[str | None, bool, bool]:
    has_ms, edge_has_src, edge_cols, parts = len(cand_tbls) > 1, False, list[str](), list[str]()
    with contextlib.suppress(Exception):
        if edge_sql is not None:
            edge_cols = [str(c[0]) for c in con.execute(f"DESCRIBE ({edge_sql})").fetchall()]
            edge_has_src = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c in edge_cols}
            if has_ms and not edge_has_src and (cr := con.execute(f"SELECT COUNT(*) FROM (SELECT 1 FROM ({edge_sql}) LIMIT 1)").fetchone()) and int(cr[0]) > 0:  # noqa: S608
                has_ms = False
    tbl_src_map, eff_canon = _clustering_source_canon_map(con, cand_tbls, cfg)
    for tbl in cand_tbls:
        with contextlib.suppress(Exception):
            raw_src = _strip_src_pfx(tbl_src_map.get(tbl.lower()) or tbl)
            canon = eff_canon.get(raw_src.lower(), raw_src)
            q_uid = su.escape_identifier(su.resolve_unique_id_col(con, tbl, source_name=canon, cfg=cfg))
            q_tbl = su.escape_identifier(tbl)
            parts.append(f"SELECT DISTINCT {_qualify_uid_sql(q_uid, su.sql_str(canon), eff_canon)} AS unique_id FROM {q_tbl}" if has_ms else f"SELECT DISTINCT {q_uid} AS unique_id FROM {q_tbl}")  # noqa: S608
    if not parts and edge_sql is not None and (not has_ms or edge_has_src):
        pref_uid = _preferred_pair_uid(cfg)
        q_el = su.escape_identifier(su.resolve_pair_id_col(edge_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l")
        q_er = su.escape_identifier(su.resolve_pair_id_col(edge_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r")
        el, er = (_qualify_uid_sql(q_el, "source_dataset_l", eff_canon), _qualify_uid_sql(q_er, "source_dataset_r", eff_canon)) if has_ms else (q_el, q_er)
        parts.append(f"SELECT {el} AS unique_id FROM ({edge_sql}) UNION SELECT {er} AS unique_id FROM ({edge_sql})")  # noqa: S608
    return (" UNION ".join(parts) if parts else None), has_ms, edge_has_src


def _stage_parquet_path(con: duckdb.DuckDBPyConnection, store: Any, rel_name: str) -> Path | None:
    if getattr(store, "in_memory", True):
        return None
    temp_dir = Path(getattr(store, "temp_dir", store.project_dir / "temp")).resolve()
    with contextlib.suppress(Exception):
        if (
            (row := con.execute("SELECT sql FROM duckdb_views() WHERE view_name = ? AND schema_name = 'main'", [su.unquote_identifier(rel_name)]).fetchone())
            and row[0]
            and (m := re.search(r"read_parquet\('((?:''|[^'])+)'\)", str(row[0]), re.IGNORECASE))
        ):
            cand = Path(m.group(1).replace("''", "'")).resolve()
            if cand.name.startswith("_fused_clusters_") and cand.parent == temp_dir:
                return cand
    return None


def _materialize_cluster_output(con: duckdb.DuckDBPyConnection, output_table: str, select_sql: str, ctx: JobContext | None) -> None:
    q_out = su.escape_identifier(output_table)
    if ctx is not None and not getattr(ctx.store, "in_memory", True) and not output_table.startswith("_fused_"):
        old_pq = _stage_parquet_path(con, ctx.store, output_table)
        stage_dir = Path(getattr(ctx.store, "temp_dir", ctx.store.project_dir / "temp"))
        stage_pq = stage_dir / f"_fused_clusters_{su.unquote_identifier(output_table)}_{uuid.uuid4().hex[:8]}.parquet"
        su.copy_parquet_atomic(con, select_sql, stage_pq)
        su.drop_rel(con, output_table)
        con.execute(f"CREATE OR REPLACE VIEW {q_out} AS SELECT cluster_id, unique_id FROM read_parquet({su.sql_str(stage_pq.resolve())})")  # noqa: S608
        if old_pq is not None and old_pq != stage_pq.resolve():
            with contextlib.suppress(OSError):
                old_pq.unlink(missing_ok=True)
        return
    su.drop_rel(con, output_table)
    con.execute(f"CREATE OR REPLACE TABLE {q_out} AS {select_sql}")


def _parse_holdout_pair_token(raw_tok: str, known_srcs: set[str]) -> tuple[str, str, str, str] | None:
    is_triple = ":::" in raw_tok
    p = raw_tok.split(":::", 3) if is_triple else raw_tok.split(":")
    if len(p) == 4 and p[1] and p[3]:
        return (p[0] or "default", p[1], p[2] or "default", p[3])
    if not is_triple and len(p) == 2 and p[0] and p[1] and p[0].lower() not in known_srcs:
        return ("default", p[0], "default", p[1])
    return None


def _collect_holdout_round_quarantine(session: Any, ho_ls_ids: set[str], known_srcs: set[str]) -> tuple[set[str], list[tuple[str, str, str, str]]]:
    ho_rids: set[str] = set()
    tok_pairs: list[tuple[str, str, str, str]] = []
    for rr in session.scalars(select(ReviewRound)).all():
        md = rr.metrics_delta_json if isinstance(rr.metrics_delta_json, Mapping) else {}
        if rr.label_set_id not in ho_ls_ids and md.get("kind") != "holdout_4band":
            continue
        ho_rids.add(str(rr.id))
        if rr.status == "aborted":
            continue
        pb = md.get("pair_band")
        for tok in [*(rr.record_ids_json or ()), *(pb.keys() if isinstance(pb, Mapping) else ())]:
            if parsed := _parse_holdout_pair_token(str(tok), known_srcs):
                tok_pairs.append(parsed)
    return ho_rids, tok_pairs


def _load_mlcl_label_rows(store: Any, known_srcs: set[str]) -> list[tuple[str, str, str, str, float, bool]]:
    if store is None or not hasattr(store, "get_sqlite_session"):
        return []
    with store.get_sqlite_session() as session:
        raw_rows = session.execute(
            text(
                "SELECT lc.src_l, lc.uid_l, lc.src_r, lc.uid_r, lc.clerical_match_score, "
                "LOWER(COALESCE(ls.kind, '')) AS ls_kind, lc.round_id "
                "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
                "WHERE lc.clerical_match_score IN (0.0, 1.0) "
                "ORDER BY lc.created_at DESC, lc.id DESC"
            )
        ).all()
        if not raw_rows:
            return []
        ho_ls_ids = {str(ls_id) for ls_id in session.scalars(select(LabelSet.id).where(text("LOWER(COALESCE(kind, '')) = 'holdout'"))).all()}
        ho_rids, tok_pairs = _collect_holdout_round_quarantine(session, ho_ls_ids, known_srcs)
        ho_lbl_rows = session.execute(
            text(
                "SELECT lc.src_l, lc.uid_l, lc.src_r, lc.uid_r, lc.round_id, LOWER(COALESCE(ls.kind, '')) "
                "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
                "WHERE LOWER(COALESCE(ls.kind, '')) = 'holdout' OR lc.round_id IS NOT NULL"
            )
        ).all()
    out = [(str(sl or ""), str(ul or ""), str(sr or ""), str(ur or ""), float(sc_v), str(lk) == "holdout" or (rid is not None and str(rid) in ho_rids)) for sl, ul, sr, ur, sc_v, lk, rid in raw_rows]
    for sl, ul, sr, ur, rid, lk in ho_lbl_rows:
        if str(lk) == "holdout" or (rid is not None and str(rid) in ho_rids):
            out.append((str(sl or ""), str(ul or ""), str(sr or ""), str(ur or ""), -1.0, True))
    out.extend((sl, ul, sr, ur, -1.0, True) for sl, ul, sr, ur in tok_pairs)
    return out


def _canon_label_endpoint(uid: str, src: str, eff_canon: Mapping[str, str], *, has_ms: bool) -> tuple[str, str]:
    raw_s = _strip_src_pfx(src.strip())
    canon_s = eff_canon.get(raw_s.lower(), raw_s) if (raw_s and raw_s.lower() != "default") else ""
    u = uid.strip()
    if ":" in u:
        pfx, rest = u.split(":", 1)
        p_clean = _strip_src_pfx(pfx.strip())
        p_canon = eff_canon.get(p_clean.lower(), p_clean)
        if canon_s and p_canon.lower() == canon_s.lower():
            u = rest
        elif not canon_s and p_clean.lower() in eff_canon:
            canon_s, u = eff_canon[p_clean.lower()], rest
    key = f"{canon_s}:{u}" if (has_ms and canon_s) else u
    return key, canon_s.lower()


def _split_mlcl_pairs(rows: Sequence[tuple[str, str, str, str, float, bool]], eff_canon: Mapping[str, str], *, has_ms: bool, require_cross_src: bool) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    parsed = [(*_canon_label_endpoint(ul, sl, eff_canon, has_ms=has_ms), *_canon_label_endpoint(ur, sr, eff_canon, has_ms=has_ms), sc_v, is_ho) for sl, ul, sr, ur, sc_v, is_ho in rows]
    ho_pairs = {(kl, kr) if kl <= kr else (kr, kl) for kl, _, kr, _, _, is_ho in parsed if is_ho}
    seen: set[tuple[str, str]] = set()
    cl_pairs: list[tuple[str, str]] = []
    ml_pairs: list[tuple[str, str]] = []
    for kl, sl, kr, sr, sc_v, is_ho in parsed:
        pair = (kl, kr) if kl <= kr else (kr, kl)
        if is_ho or kl == kr or pair in ho_pairs or pair in seen:
            continue
        seen.add(pair)
        if sc_v == 0.0:
            cl_pairs.append(pair)
        elif sc_v == 1.0 and (not require_cross_src or (sl != sr and bool(sl) and bool(sr))):
            ml_pairs.append(pair)
    return cl_pairs, ml_pairs


def resolve_store_mlcl_pairs(store: Any, eff_canon: Mapping[str, str], *, has_ms: bool, use_sbl: bool, eff_cfg: Mapping[str, Any] | None) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    known_srcs = {k.lower() for k in eff_canon} | {v.lower() for v in eff_canon.values()} | {"default"}
    if store is None or not (rows := _load_mlcl_label_rows(store, known_srcs)):
        return [], []
    require_cross = has_ms and (use_sbl or su.normalize_link_mode((eff_cfg or {}).get("link_mode"), default="") in ("link", "link_only"))
    return _split_mlcl_pairs(rows, eff_canon, has_ms=has_ms, require_cross_src=require_cross)


def _resolve_human_mlcl_pairs(ctx: JobContext | None, eff_canon: Mapping[str, str], *, has_ms: bool, use_sbl: bool, eff_cfg: Mapping[str, Any] | None) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    return resolve_store_mlcl_pairs(ctx.store if ctx is not None else None, eff_canon, has_ms=has_ms, use_sbl=use_sbl, eff_cfg=eff_cfg)


def _apply_human_mlcl_constraints(
    con: duckdb.DuckDBPyConnection, ctx: JobContext | None, all_nodes_sql: str | None, eff_canon: Mapping[str, str], threshold_match_weight: float, *, has_ms: bool, use_sbl: bool, eff_cfg: Mapping[str, Any] | None
) -> None:
    cl_pairs, ml_pairs = _resolve_human_mlcl_pairs(ctx, eff_canon, has_ms=has_ms, use_sbl=use_sbl, eff_cfg=eff_cfg)
    del_pairs = cl_pairs + ml_pairs
    if not del_pairs:
        return
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    tok = uuid.uuid4().hex[:8]
    del_tbl, ml_tbl = f"_fused_mlcl_del_{tok}", f"_fused_mlcl_ml_{tok}"
    raw_con.register(del_tbl, pa.table({"u": pa.array([u for u, _ in del_pairs], type=pa.string()), "v": pa.array([v for _, v in del_pairs], type=pa.string())}))
    if ml_pairs and all_nodes_sql:
        raw_con.register(ml_tbl, pa.table({"u": pa.array([u for u, _ in ml_pairs], type=pa.string()), "v": pa.array([v for _, v in ml_pairs], type=pa.string())}))
    try:
        con.execute(
            f'DELETE FROM _fused_clustering_edges e WHERE EXISTS (SELECT 1 FROM "{del_tbl}" c '  # noqa: S608
            "WHERE LEAST(CAST(e.unique_id_l AS VARCHAR), CAST(e.unique_id_r AS VARCHAR)) = c.u "
            "AND GREATEST(CAST(e.unique_id_l AS VARCHAR), CAST(e.unique_id_r AS VARCHAR)) = c.v)"
        )
        if ml_pairs and all_nodes_sql:
            edge_types = {str(r[0]).lower(): str(r[1]) for r in con.execute("DESCRIBE _fused_clustering_edges").fetchall()}
            lt, rt = edge_types.get("unique_id_l", "VARCHAR"), edge_types.get("unique_id_r", "VARCHAR")
            max_row = con.execute("SELECT COALESCE(MAX(match_weight), 0.0) FROM _fused_clustering_edges").fetchone()
            max_w = float(max_row[0] or 0.0) if max_row else 0.0
            tau = float(threshold_match_weight)
            ml_w = max(tau, 2.0 * max_w - tau, 0.0) + 1e5
            con.execute(
                "INSERT INTO _fused_clustering_edges (unique_id_l, unique_id_r, match_weight, match_probability) "  # noqa: S608
                f"WITH an AS ({all_nodes_sql}) SELECT TRY_CAST(al.unique_id AS {lt}), TRY_CAST(ar.unique_id AS {rt}), {ml_w}::DOUBLE, 1.0::DOUBLE "
                f'FROM "{ml_tbl}" m JOIN an al ON CAST(al.unique_id AS VARCHAR) = m.u JOIN an ar ON CAST(ar.unique_id AS VARCHAR) = m.v '
                f"WHERE TRY_CAST(al.unique_id AS {lt}) IS NOT NULL AND TRY_CAST(ar.unique_id AS {rt}) IS NOT NULL AND CAST(al.unique_id AS VARCHAR) != CAST(ar.unique_id AS VARCHAR)"
            )
    finally:
        with contextlib.suppress(Exception):
            raw_con.unregister(del_tbl)
        if ml_pairs and all_nodes_sql:
            with contextlib.suppress(Exception):
                raw_con.unregister(ml_tbl)


def _execute_correlation_clustering(
    con: duckdb.DuckDBPyConnection, output_table: str, all_nodes_sql: str | None, ctx: JobContext | None, *, threshold_match_weight: float, cl_pairs: Sequence[tuple[str, str]], ml_pairs: Sequence[tuple[str, str]], seed: int
) -> None:
    stream_corr = ctx is not None and not getattr(ctx.store, "in_memory", True) and not output_table.startswith("_fused_")
    corr_target = "_fused_corr_out" if stream_corr else output_table
    su.drop_rel(con, corr_target)
    nodes_sql = all_nodes_sql or "SELECT unique_id_l AS unique_id FROM _fused_clustering_edges UNION SELECT unique_id_r AS unique_id FROM _fused_clustering_edges"
    con.execute(f"CREATE OR REPLACE TEMP TABLE _fused_corr_all_nodes AS {nodes_sql}")
    try:
        cluster_correlation_leiden(
            con=con, nodes_table="_fused_corr_all_nodes", edges_table="_fused_clustering_edges", output_table=corr_target, threshold_match_weight=threshold_match_weight, cannot_link_pairs=cl_pairs, must_link_pairs=ml_pairs, seed=seed
        )
        if stream_corr:
            _materialize_cluster_output(con, output_table, 'SELECT cluster_id, unique_id FROM "_fused_corr_out"', ctx)
    finally:
        su.drop_rel(con, "_fused_corr_all_nodes")
        if stream_corr:
            su.drop_rel(con, "_fused_corr_out")


def _execute_clustering_mode(
    con: duckdb.DuckDBPyConnection, output_table: str, all_nodes_sql: str | None, use_single_best: bool, ties_method: str, ctx: JobContext | None, seed: int = 42, *, threshold_match_weight: float | None = None
) -> None:
    if use_single_best:
        stream_sbl = ctx is not None and not getattr(ctx.store, "in_memory", True) and not output_table.startswith("_fused_")
        sbl_target = "_fused_sbl_out" if stream_sbl else output_table
        su.drop_rel(con, sbl_target)
        con.execute(f"CREATE OR REPLACE TEMP TABLE _fused_sbl_all_nodes AS {all_nodes_sql or 'SELECT unique_id_l AS unique_id FROM _fused_clustering_edges UNION SELECT unique_id_r AS unique_id FROM _fused_clustering_edges'}")  # noqa: S608
        try:
            sc.cluster_single_best_links_standalone(
                con=con, nodes_table="_fused_sbl_all_nodes", edges_table="_fused_clustering_edges", output_table_name=sbl_target, ties_method=ties_method, seed=seed, threshold_match_weight=threshold_match_weight
            )
            if stream_sbl:
                _materialize_cluster_output(con, output_table, 'SELECT cluster_id, unique_id FROM "_fused_sbl_out"', ctx)
        finally:
            su.drop_rel(con, "_fused_sbl_all_nodes")
            if stream_sbl:
                su.drop_rel(con, "_fused_sbl_out")
        return
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_active_edges_noself AS SELECT unique_id_l, unique_id_r FROM _fused_clustering_edges WHERE unique_id_l != unique_id_r; CREATE OR REPLACE TEMP TABLE _fused_active_nodes AS SELECT DISTINCT unique_id FROM (SELECT unique_id_l AS unique_id FROM _fused_active_edges_noself UNION ALL SELECT unique_id_r AS unique_id FROM _fused_active_edges_noself);"
    )
    if (act_row := con.execute("SELECT COUNT(*) FROM _fused_active_nodes").fetchone()) and int(act_row[0]) > 0:
        sc.cluster_active_nodes_standalone(con=con, active_nodes_table="_fused_active_nodes", active_edges_table="_fused_active_edges_noself", output_table_name="_fused_cc_nodes")
        if ctx is not None:
            ctx.check_cancelled()
    else:
        con.execute("CREATE OR REPLACE TEMP TABLE _fused_cc_nodes (node_id VARCHAR, cluster_id VARCHAR)")
    select_sql = (
        f"WITH all_nodes AS ({all_nodes_sql}) SELECT c.cluster_id, c.node_id AS unique_id FROM _fused_cc_nodes c UNION ALL SELECT a.unique_id AS cluster_id, a.unique_id FROM all_nodes a LEFT JOIN _fused_cc_nodes c ON CAST(a.unique_id AS VARCHAR) = CAST(c.node_id AS VARCHAR) WHERE c.node_id IS NULL"  # noqa: S608
        if all_nodes_sql
        else "WITH pn AS (SELECT unique_id_l AS unique_id FROM _fused_clustering_edges UNION SELECT unique_id_r AS unique_id FROM _fused_clustering_edges) SELECT COALESCE(c.cluster_id, p.unique_id) AS cluster_id, p.unique_id FROM pn p LEFT JOIN _fused_cc_nodes c ON CAST(p.unique_id AS VARCHAR) = CAST(c.node_id AS VARCHAR)"
    )
    _materialize_cluster_output(con, output_table, select_sql, ctx)


def _dispatch_clustering_method(
    con: duckdb.DuckDBPyConnection,
    output_table: str,
    all_nodes_sql: str | None,
    eff_canon: Mapping[str, str],
    eff_cfg: Mapping[str, Any] | None,
    ctx: JobContext | None,
    *,
    use_corr: bool,
    use_sbl: bool,
    ties_method: str,
    threshold_match_weight: float,
    has_ms: bool,
) -> None:
    seed = su.resolve_project_seed(eff_cfg, (ctx.params or {}).get("seed") if ctx is not None and ctx.params else None)
    if use_corr:
        cl_pairs, ml_pairs = _resolve_human_mlcl_pairs(ctx, eff_canon, has_ms=has_ms, use_sbl=False, eff_cfg=eff_cfg)
        if ctx is not None:
            ctx.check_cancelled()
        _execute_correlation_clustering(con, output_table, all_nodes_sql, ctx, threshold_match_weight=threshold_match_weight, cl_pairs=cl_pairs, ml_pairs=ml_pairs, seed=seed)
        return
    _apply_human_mlcl_constraints(con, ctx, all_nodes_sql, eff_canon, threshold_match_weight, has_ms=has_ms, use_sbl=use_sbl, eff_cfg=eff_cfg)
    if ctx is not None:
        ctx.check_cancelled()
    _execute_clustering_mode(con, output_table, all_nodes_sql, use_sbl, ties_method, ctx, seed=seed, threshold_match_weight=threshold_match_weight)


def cluster_predictions(
    con: duckdb.DuckDBPyConnection,
    scored_dir: Path | Sequence[Path | str] | str | None = None,
    threshold_match_weight: float = 0.0,
    output_table: str = "clusters",
    method: str = "connected_components",
    single_best_links: bool = False,
    input_tables: Sequence[str] | str | None = None,
    ctx: JobContext | None = None,
    scored_table: str | None = None,
    ties_method: str = "lowest_id",
    cfg: Mapping[str, Any] | None = None,
) -> ClusterSummary:
    if ctx is not None:
        ctx.check_cancelled()
    eff_cfg = cfg if cfg is not None else (ctx.store.read_config() if (ctx is not None and hasattr(ctx.store, "read_config")) else None)
    use_sbl = single_best_links or method.lower() == "single_best_links"
    use_corr = not use_sbl and method.lower() == "correlation_clustering"
    method_label = "single_best_links" if use_sbl else ("correlation_clustering" if use_corr else "connected_components")
    edge_sql, p_paths = _resolve_edge_source(con, scored_dir, scored_table)
    if edge_sql is not None and p_paths and not use_corr:
        edge_sql = _maybe_cache_edges_above_min(con, edge_sql, p_paths, threshold_match_weight, ctx)
    cand_tbls = _discover_entity_input_tables(con, input_tables, ctx, cfg=eff_cfg)
    all_nodes_sql, has_ms, edge_has_src = _build_all_nodes_sql(con, cand_tbls, edge_sql, cfg=eff_cfg)
    q_out = su.escape_identifier(output_table)
    if edge_sql is None:
        if all_nodes_sql:
            _materialize_cluster_output(con, output_table, f"WITH an AS ({all_nodes_sql}) SELECT unique_id AS cluster_id, unique_id FROM an", ctx)  # noqa: S608
            rc = int((con.execute(f"SELECT COUNT(*) FROM {q_out}").fetchone() or (0,))[0])  # noqa: S608
            return ClusterSummary(output_table, rc, rc, 0, 1 if rc > 0 else 0, rc, method_label)
        su.drop_rel(con, output_table)
        con.execute(f"CREATE OR REPLACE TABLE {q_out} (cluster_id VARCHAR, unique_id BIGINT)")
        return ClusterSummary(output_table, 0, 0, 0, 0, 0, method_label)
    _, eff_canon = _clustering_source_canon_map(con, cand_tbls, eff_cfg)
    edge_cols = [str(c[0]) for c in con.execute(f"DESCRIBE ({edge_sql})").fetchall()]
    pref_uid = _preferred_pair_uid(eff_cfg)
    q_el = su.escape_identifier(su.resolve_pair_id_col(edge_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l")
    q_er = su.escape_identifier(su.resolve_pair_id_col(edge_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r")
    ul, ur = (_qualify_uid_sql(q_el, "source_dataset_l", eff_canon), _qualify_uid_sql(q_er, "source_dataset_r", eff_canon)) if (has_ms and edge_has_src) else (q_el, q_er)
    sbl_cross = f" AND LOWER({_canon_src_sql('source_dataset_l', eff_canon)}) != LOWER({_canon_src_sql('source_dataset_r', eff_canon)})" if (use_sbl and has_ms and edge_has_src) else ""
    mp_sel = "COALESCE(match_probability, 1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0))))" if "match_probability" in {c.lower() for c in edge_cols} else "1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0)))"
    where_sql = "" if use_corr else f" WHERE COALESCE(match_weight, 0.0) >= {float(threshold_match_weight)}{sbl_cross}"
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _fused_clustering_edges AS WITH se AS ({edge_sql}) SELECT {ul} AS unique_id_l, {ur} AS unique_id_r, COALESCE(match_weight, 0.0) AS match_weight, {mp_sel} AS match_probability FROM se{where_sql}"  # noqa: S608
    )
    try:
        _dispatch_clustering_method(con, output_table, all_nodes_sql, eff_canon, eff_cfg, ctx, use_corr=use_corr, use_sbl=use_sbl, ties_method=ties_method, threshold_match_weight=threshold_match_weight, has_ms=has_ms)
    finally:
        for t in ("_fused_clustering_edges", "_fused_active_edges_noself", "_fused_active_nodes", "_fused_cc_nodes"):
            su.drop_rel(con, t)
    s = summarize_cluster_sizes(con, output_table)
    return ClusterSummary(output_table, s["total_clusters"], s["singletons"], s["multi_record_clusters"], s["max_cluster_size"], s["total_records"], method_label)


def _cleanup_stale_cluster_variants(store: ProjectStore, cur: Any, model_version: str, cache_dir: Path | None, target_pq: Path | None) -> None:
    target_norm = os.path.normcase(target_pq.resolve()) if target_pq is not None else None
    hydrated = getattr(store, "_hydrated_views", None)
    for variant in _model_version_variants(model_version):
        if variant.lower() != model_version.lower():
            sib_rel = f"clusters_{variant}"
            su.drop_rel(cur, sib_rel)
            if isinstance(hydrated, set):
                hydrated.discard(sib_rel)
        if cache_dir is not None and target_norm is not None:
            sib_pq = cache_dir / f"clusters_{variant}.parquet"
            if os.path.normcase(sib_pq.resolve()) != target_norm:
                with contextlib.suppress(OSError):
                    sib_pq.unlink(missing_ok=True)


def _write_clusters_cache_parquet(store: ProjectStore, cur: Any, query_sql: str, model_version: str, target_table: str) -> None:
    cache_dir = getattr(store, "cache_dir", store.project_dir / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_pq = cache_dir / f"clusters_{model_version}.parquet"
    try:
        store.write_parquet_atomic(query_sql, target_pq, con=cur, mount_view_as=target_table)
    except Exception:
        with contextlib.suppress(Exception):
            store.hydrate_views(con=getattr(cur, "_raw", getattr(cur, "_cursor", cur)))
        raise
    _cleanup_stale_cluster_variants(store, cur, model_version, cache_dir, target_pq)


def _resolve_hairball_cutoff(metrics: GraphMetricsSummary | dict[str, Any] | None, hairball_node_cutoff: int | None) -> int:
    if hairball_node_cutoff is not None:
        return max(1, int(hairball_node_cutoff))
    if isinstance(metrics, Mapping) and metrics.get("hairball_node_cutoff") is not None:
        return max(1, int(metrics["hairball_node_cutoff"]))
    if (gm_cut := getattr(metrics, "hairball_node_cutoff", None)) is not None:
        return max(1, int(gm_cut))
    return HAIRBALL_NODE_LIMIT


def _build_cluster_kpis(sz: dict[str, Any], metrics: GraphMetricsSummary | dict[str, Any] | None) -> dict[str, Any]:
    m_dict = (metrics.to_dict() if hasattr(metrics, "to_dict") else dict(metrics)) if metrics is not None else {}
    kpis: dict[str, Any] = {
        "total_clusters": sz["total_clusters"],
        "singletons": sz["singletons"],
        "multi_record_clusters": sz["multi_record_clusters"],
        "max_cluster_size": sz["max_cluster_size"],
        "size_histogram": sz["size_histogram"],
        "density_summary": m_dict.get("density_summary", {"mean_density": 1.0}),
        "suspicious_clusters": m_dict.get("suspicious_clusters", []),
    }
    if m_dict.get("truth_col"):
        kpis["truth_col"] = m_dict["truth_col"]
    return kpis


def _persist_empty_clusters_table(store: ProjectStore, cur: Any, model_version: str, target_table: str) -> dict[str, Any]:
    q_target = su.escape_identifier(target_table)
    su.drop_rel(cur, "clusters")
    su.drop_rel(cur, target_table)
    if store.in_memory:
        cur.execute(f"CREATE OR REPLACE TABLE {q_target} (cluster_id VARCHAR, unique_id VARCHAR)")
        _cleanup_stale_cluster_variants(store, cur, model_version, None, None)
    else:
        _write_clusters_cache_parquet(store, cur, "SELECT CAST(NULL AS VARCHAR) AS cluster_id, CAST(NULL AS VARCHAR) AS unique_id WHERE FALSE", model_version, target_table)
    if target_table != "clusters":
        cur.execute(f'CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM {q_target}')  # noqa: S608
    return {"total_clusters": 0, "singletons": 0, "multi_record_clusters": 0, "max_cluster_size": 0, "size_histogram": {}, "density_summary": {"mean_density": 1.0, "min_density": 1.0, "max_density": 1.0}, "suspicious_clusters": []}


def _verify_no_cluster_row_drops(cur: Any, clusters_table: str) -> tuple[int, str]:
    q_src = su.escape_identifier(clusters_table)
    src_cols = {c.lower(): c for c in su.describe_cols(cur, clusters_table)}
    uid_col = src_cols.get("unique_id") or src_cols.get("id") or "unique_id"
    q_uid = su.escape_identifier(uid_col)
    if "source_dataset" in src_cols:
        q_sd = su.escape_identifier(src_cols["source_dataset"])
        key_expr = _qualify_uid_sql(q_uid, q_sd, lower_pfx=True)
        sel_cols = f"cluster_id, {_qualify_uid_sql(q_uid, q_sd)} AS unique_id"
        part_expr = key_expr
    else:
        key_expr = f"CAST({q_uid} AS VARCHAR)"
        sel_cols = f"cluster_id, {q_uid} AS unique_id" if uid_col != "unique_id" else "cluster_id, unique_id"
        part_expr = q_uid
    row = cur.execute(f"SELECT COUNT(*), COUNT(DISTINCT CASE WHEN {q_uid} IS NOT NULL THEN {key_expr} END) FROM {q_src}").fetchone()  # noqa: S608
    tot_in, dist_in = (int(row[0] or 0), int(row[1] or 0)) if row else (0, 0)
    if dist_in != tot_in:
        raise ValueError(f"Refusing to persist clusters from '{clusters_table}': {tot_in - dist_in} duplicate or NULL unique_id row(s) would be dropped.")
    return tot_in, f"SELECT {sel_cols} FROM {q_src} QUALIFY ROW_NUMBER() OVER (PARTITION BY {part_expr} ORDER BY cluster_id) = 1"  # noqa: S608


def _persist_inmem_populated_clusters(store: ProjectStore, cur: Any, model_version: str, target_table: str, dedup_sql: str, expected_rows: int) -> dict[str, Any]:
    q_target = su.escape_identifier(target_table)
    stg_table = f"{target_table}__staging"
    q_stg = su.escape_identifier(stg_table)
    cur.execute(f"CREATE OR REPLACE TABLE {q_stg} AS {dedup_sql}")
    try:
        sz = summarize_cluster_sizes(cur, stg_table)
        if int(sz["total_records"]) != expected_rows:
            raise ValueError(f"Cluster persistence row mismatch for '{target_table}': expected {expected_rows}, got {sz['total_records']}.")
        if target_table != "clusters":
            su.drop_rel(cur, "clusters")
        su.drop_rel(cur, target_table)
        cur.execute(f"ALTER TABLE {q_stg} RENAME TO {q_target}")
        _cleanup_stale_cluster_variants(store, cur, model_version, None, None)
        if target_table != "clusters":
            cur.execute(f'CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM {q_target}')  # noqa: S608
    finally:
        su.drop_rel(cur, stg_table)
    return sz


def _persist_populated_clusters_table(store: ProjectStore, cur: Any, model_version: str, target_table: str, clusters_table: str, metrics: GraphMetricsSummary | dict[str, Any] | None) -> dict[str, Any]:
    q_target = su.escape_identifier(target_table)
    tot_in, dedup_sql = _verify_no_cluster_row_drops(cur, clusters_table)
    if store.in_memory:
        return _build_cluster_kpis(_persist_inmem_populated_clusters(store, cur, model_version, target_table, dedup_sql, tot_in), metrics)
    stage_pq = _stage_parquet_path(cur, store, clusters_table) if clusters_table == "clusters" and target_table != "clusters" else None
    _write_clusters_cache_parquet(store, cur, dedup_sql, model_version, target_table)
    if target_table != "clusters":
        su.drop_rel(cur, "clusters")
        cur.execute(f'CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM {q_target}')  # noqa: S608
    if stage_pq is not None:
        with contextlib.suppress(OSError):
            stage_pq.unlink(missing_ok=True)
    sz = summarize_cluster_sizes(cur, target_table)
    if int(sz["total_records"]) != tot_in:
        raise ValueError(f"Cluster persistence row mismatch for '{target_table}': expected {tot_in}, got {sz['total_records']}.")
    return _build_cluster_kpis(sz, metrics)


def persist_clusters(
    store: ProjectStore,
    model_version: str,
    clusters_table: str = "clusters",
    metrics: GraphMetricsSummary | dict[str, Any] | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
    threshold_weight: float | None = None,
    hairball_node_cutoff: int | None = None,
) -> None:
    model_version = canonical_model_version_id(model_version)
    eff_cutoff = _resolve_hairball_cutoff(metrics, hairball_node_cutoff)
    should_close, cur = con is None, (store.get_duckdb_cursor() if con is None else con)
    try:
        target_table = f"clusters_{model_version}"
        kpis = _persist_empty_clusters_table(store, cur, model_version, target_table) if not _table_exists(cur, clusters_table) else _persist_populated_clusters_table(store, cur, model_version, target_table, clusters_table, metrics)
        _check_con_cancelled(cur)

        @retriable_uow()
        def _save_model_metrics() -> None:
            with store.uow() as session:
                variants = _model_version_variants(model_version)
                mv = next((target for v in variants if (target := session.get(ModelVersion, v)) is not None), None)
                if mv is None:
                    mv = session.scalar(select(ModelVersion).where(ModelVersion.version.in_(variants)))
                if mv is not None:
                    mv.metrics_json = {**(mv.metrics_json or {}), "cluster_metrics": kpis, "hairball_node_cutoff": eff_cutoff}
                    if threshold_weight is not None:
                        mv.threshold_weight = float(threshold_weight)
                    session.add(mv)

        _save_model_metrics()
    finally:
        if should_close:
            cur.close()


def _resolve_clusters_view_version(con: duckdb.DuckDBPyConnection, tbl: str) -> str | None:
    if tbl.startswith("clusters_"):
        return tbl.removeprefix("clusters_")
    with contextlib.suppress(Exception):
        if (row := con.execute("SELECT sql FROM duckdb_views() WHERE view_name = ? AND schema_name = 'main'", [tbl]).fetchone()) and row[0]:
            v_sql = str(row[0])
            if m := (re.search(r"clusters_(v[A-Za-z0-9_-]+)\.parquet\b", v_sql, re.IGNORECASE) or re.search(r'\bFROM\s+(?:"?main"?\.)?"?clusters_(v[A-Za-z0-9_-]+)"?', v_sql, re.IGNORECASE)):
                return m.group(1)
        if (rev := con.execute("SELECT view_name FROM duckdb_views() WHERE schema_name = 'main' AND view_name LIKE 'clusters_v%' AND regexp_matches(sql, '\\bFROM\\s+\"?clusters\"?\\b', 'i') LIMIT 1").fetchone()) and rev[0]:
            return str(rev[0]).removeprefix("clusters_")
    return None


def _resolve_target_bridge_clusters_table(con: duckdb.DuckDBPyConnection, model_version: str | None) -> str | None:
    if model_version:
        for ver in _model_version_variants(model_version):
            cand = f"clusters_{ver}"
            if su.SAFE_IDENTIFIER_REGEX.match(cand) and su.table_exists(con, cand):
                return cand
    return su.resolve_active_clusters_table(con)


def _cleanup_bridge_backup(store: ProjectStore, bak_pq: Path | None, bak_tbl: str) -> None:
    if bak_pq is not None:
        with contextlib.suppress(OSError):
            bak_pq.unlink(missing_ok=True)
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as dcon:
        su.drop_rel(dcon, bak_tbl)


def resolve_clusters_uid_col(con: Any, tbl: str, cfg: Mapping[str, Any] | None = None) -> str:
    cols = su.describe_cols(con, tbl)
    non_meta = [c for c in cols if c.lower() not in ("cluster_id", "source_dataset")]
    cm = {c.lower(): c for c in non_meta}
    if cfg and (hit := su.resolve_unique_id_col(con, tbl, cfg=dict(cfg))) in non_meta:
        return hit
    return cm.get("unique_id") or cm.get("id") or (non_meta[0] if non_meta else "unique_id")


_resolve_clusters_uid_col = resolve_clusters_uid_col


def _restore_inmem_bridge_backup(rcon: duckdb.DuckDBPyConnection, bak_tbl: str, mount_name: str, existing_rels: list[str]) -> None:
    su.drop_rel(rcon, mount_name)
    rcon.execute(f"ALTER TABLE {su.escape_identifier(bak_tbl)} RENAME TO {su.escape_identifier(mount_name)}")
    for r_name in existing_rels:
        if r_name != mount_name:
            su.drop_rel(rcon, r_name)
            rcon.execute(f"CREATE OR REPLACE VIEW {su.escape_identifier(r_name)} AS {su.project_select_sql(rcon, mount_name)}")


def _rollback_bridge_clusters(store: ProjectStore, tbl: str, target_pq: Path, bak_pq: Path | None, bak_tbl: str, existing_rels: list[str], *, in_mem: bool, had_pq: bool, update_active: bool) -> None:
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as rcon:
        if bak_pq is not None and bak_pq.is_file():
            su.replace_atomic(bak_pq, target_pq)
            store.hydrate_views(con=rcon)
            return
        if not in_mem and not had_pq:
            with contextlib.suppress(OSError):
                target_pq.unlink(missing_ok=True)
        if su.table_exists(rcon, bak_tbl):
            _restore_inmem_bridge_backup(rcon, bak_tbl, "clusters" if update_active else tbl, existing_rels)
        elif not in_mem and not had_pq:
            for r_name in {tbl, "clusters", *existing_rels} if update_active else {tbl, *existing_rels}:
                su.drop_rel(rcon, r_name)
            store.hydrate_views(con=rcon)


def _snapshot_bridge_clusters_state(con: duckdb.DuckDBPyConnection, store: ProjectStore, tbl: str, target_pq: Path, existing_rels: list[str], *, update_active: bool) -> Callable[[bool], None]:
    in_mem = getattr(store, "in_memory", False)
    bak_pq: Path | None = None
    bak_tbl = f"_fused_br_bak_{uuid.uuid4().hex[:8]}"
    had_pq = not in_mem and target_pq.is_file()
    if had_pq:
        bak_pq = target_pq.with_name(f".{target_pq.name}.{uuid.uuid4().hex[:8]}.bak")
        shutil.copyfile(target_pq, bak_pq)
    else:
        con.execute(f"CREATE TABLE {su.escape_identifier(bak_tbl)} AS {su.project_select_sql(con, tbl)}")
    return lambda ok: _cleanup_bridge_backup(store, bak_pq, bak_tbl) if ok else _rollback_bridge_clusters(store, tbl, target_pq, bak_pq, bak_tbl, existing_rels, in_mem=in_mem, had_pq=had_pq, update_active=update_active)


def _normalize_bridge_src_and_uid(br_uid: str, br_src: str | None, src_map: Mapping[str, str]) -> tuple[str, str, str]:
    raw_s = _strip_src_pfx(br_src.strip()) if br_src and br_src.strip() else ""
    canon_s = src_map.get(raw_s.lower(), raw_s) if raw_s else ""
    clean_low = canon_s.lower() if canon_s and canon_s.lower() != "default" else ""
    bare_uid = br_uid.split(":", 1)[1] if clean_low and ":" in br_uid and _strip_src_pfx(br_uid.split(":", 1)[0].strip()).lower() == clean_low else br_uid
    return canon_s, clean_low, bare_uid


def _is_multisource_bridge_table(con: duckdb.DuckDBPyConnection, q_tbl: str, q_uid: str, clean_low: str, bare_uid: str, cfg: Mapping[str, Any] | None, src_map: Mapping[str, str] | None = None) -> bool:
    if not clean_low:
        return False
    srcs = (cfg or {}).get("sources") or ()
    if len(srcs) >= 2 and su.resolve_link_type(dict(cfg or {}), len(srcs)) != "dedupe_only":
        return True
    if _is_explicit_single_dedupe(cfg):
        return False
    norm_col = _normalize_uid_col_sql(q_uid, src_map, lower_pfx=True, is_ms=True)
    return con.execute(f"SELECT 1 FROM {q_tbl} WHERE {norm_col} = ? LIMIT 1", [f"{clean_low}:{bare_uid}"]).fetchone() is not None  # noqa: S608


def _sql_in_list(vals: Sequence[str]) -> str:
    return ", ".join(su.sql_str(v) for v in vals)


def _build_bridge_uid_predicate(con: duckdb.DuckDBPyConnection, q_tbl: str, q_uid: str, q_src: str | None, br_uid: str, br_src: str | None, cfg: Mapping[str, Any] | None) -> tuple[str, str, str | None, str]:
    src_map = _configured_source_canon_map(cfg)
    canon_s, clean_low, bare_uid = _normalize_bridge_src_and_uid(br_uid, br_src, src_map)
    norm_ms_uid = _normalize_uid_col_sql(q_uid, src_map, lower_pfx=True, is_ms=True)
    if q_src is not None and clean_low:
        row_src_low = f"LOWER({_canon_src_sql(q_src, src_map)})"
        uid_cands = list(dict.fromkeys([br_uid, bare_uid, f"{canon_s}:{bare_uid}", f"{clean_low}:{bare_uid}"]))
        target_qual = su.sql_str(f"{clean_low}:{bare_uid}")
        pred = (
            f"(((CAST({q_uid} AS VARCHAR) IN ({_sql_in_list(uid_cands)}) OR {norm_ms_uid} = {target_qual}) AND {row_src_low} = {su.sql_str(clean_low)}) "
            f"OR (({q_src} IS NULL OR TRIM(CAST({q_src} AS VARCHAR)) = '') AND {norm_ms_uid} = {target_qual}))"
        )
        return pred, bare_uid, canon_s, f"{canon_s}:{bare_uid}"
    if _is_multisource_bridge_table(con, q_tbl, q_uid, clean_low, bare_uid, cfg, src_map):
        pref_cands = list(dict.fromkeys([f"{clean_low}:{bare_uid}", _lower_pfx(br_uid, is_ms=True, source_canon_map=src_map)]))
        qual_ins = f"{canon_s}:{bare_uid}"
        return f"{norm_ms_uid} IN ({_sql_in_list(pref_cands)})", qual_ins, None, qual_ins
    return f"CAST({q_uid} AS VARCHAR) = {su.sql_str(br_uid)}", br_uid, (canon_s or None if q_src is not None else None), br_uid


def _bridge_row_predicate(uid_pred: str, pseudo_cid: str, cand_cids: list[str], action: str) -> str:
    if action == "merge" and cand_cids:
        return f"({uid_pred} OR CAST(cluster_id AS VARCHAR) = {su.sql_str(pseudo_cid)} OR CAST(cluster_id AS VARCHAR) IN ({_sql_in_list(cand_cids)}))"
    if action in ("attach", "merge"):
        return f"({uid_pred} OR CAST(cluster_id AS VARCHAR) = {su.sql_str(pseudo_cid)})"
    return uid_pred


def _build_bridge_resolution_sql(con: duckdb.DuckDBPyConnection, tbl: str, br_uid: str, br_src: str | None, cand_cids: list[str], action: str, target_cid: str, cfg: Mapping[str, Any] | None) -> str:
    q_tbl = su.escape_identifier(tbl)
    desc = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {q_tbl}").fetchall()]
    lmap = {c.lower(): (c, t) for c, t in desc}
    uid_col = resolve_clusters_uid_col(con, tbl, cfg)
    uid_type = lmap.get(uid_col.lower(), (uid_col, "VARCHAR"))[1]
    src_col = lmap["source_dataset"][0] if "source_dataset" in lmap else None
    q_uid = su.escape_identifier(uid_col)
    q_src = su.escape_identifier(src_col) if src_col else None
    uid_pred, ins_uid, ins_src, pseudo_cid = _build_bridge_uid_predicate(con, q_tbl, q_uid, q_src, br_uid, br_src, cfg)
    actual_row = con.execute(f"SELECT CAST(cluster_id AS VARCHAR) FROM {q_tbl} WHERE {uid_pred} LIMIT 1").fetchone()  # noqa: S608
    eff_bridge_cid = str(actual_row[0]) if (actual_row and actual_row[0] is not None) else pseudo_cid
    row_pred = _bridge_row_predicate(uid_pred, eff_bridge_cid, cand_cids, action)
    other_cols = [su.escape_identifier(c) for c, _ in desc if c.lower() != "cluster_id"]
    other_sel = f", {', '.join(other_cols)}" if other_cols else ""
    ins_cols = [f"CAST({su.sql_str(target_cid)} AS VARCHAR) AS cluster_id", f"TRY_CAST({su.sql_str(ins_uid)} AS {uid_type}) AS {q_uid}"]
    if q_src is not None:
        src_lit = "NULL" if ins_src is None else su.sql_str(ins_src)
        ins_cols.append(f"CAST({src_lit} AS VARCHAR) AS {q_src}")
    return (
        f"SELECT CASE WHEN {row_pred} THEN CAST({su.sql_str(target_cid)} AS VARCHAR) ELSE CAST(cluster_id AS VARCHAR) END AS cluster_id{other_sel} FROM {q_tbl} "  # noqa: S608
        f"UNION ALL BY NAME SELECT {', '.join(ins_cols)} WHERE NOT EXISTS (SELECT 1 FROM {q_tbl} WHERE {uid_pred})"
    )


def _resolve_bridge_target_parquet(con: duckdb.DuckDBPyConnection, store: ProjectStore, tbl: str, model_version: str | None, cfg: Mapping[str, Any] | None) -> tuple[Path, list[str]]:
    cache_dir = getattr(store, "cache_dir", store.project_dir / "cache")
    raw_ver = _resolve_clusters_view_version(con, tbl) or str((cfg or {}).get("active_model_version") or "v1")
    ver = canonical_model_version_id(model_version) if model_version else canonical_model_version_id(raw_ver)
    v_rels = [f"clusters_{v}" for v in _model_version_variants(ver)]
    existing_rels = [r for r in dict.fromkeys([tbl, *v_rels]) if r != "clusters" and su.table_exists(con, r)]
    if tbl.startswith("clusters_"):
        return cache_dir / f"{tbl}.parquet", existing_rels
    existing_pq = None if getattr(store, "in_memory", False) else next((p for r in v_rels if (p := cache_dir / f"{r}.parquet").is_file()), None)
    stem = existing_rels[0] if existing_rels else f"clusters_{ver}"
    return existing_pq or (cache_dir / f"{stem}.parquet"), existing_rels


def _remount_sibling_cluster_views(con: duckdb.DuckDBPyConnection, store: ProjectStore, target_pq: Path, mount_target: str, existing_rels: Sequence[str]) -> None:
    has_disk_pq = not getattr(store, "in_memory", False) and target_pq.is_file()
    for rel_name in existing_rels:
        if rel_name != mount_target:
            su.drop_rel(con, rel_name)
            view_sel = f"SELECT * FROM read_parquet({su.sql_str(target_pq.resolve())})" if has_disk_pq else su.project_select_sql(con, mount_target)  # noqa: S608
            con.execute(f"CREATE OR REPLACE VIEW {su.escape_identifier(rel_name)} AS {view_sel}")


def apply_bridge_resolution_to_clusters(store: ProjectStore, br_uid: str, cand_cids: list[str], action: str, target_cid: str, *, br_src: str | None = None, model_version: str | None = None) -> Callable[[bool], None]:
    con = store.get_duckdb_cursor()
    try:
        if (tbl := _resolve_target_bridge_clusters_table(con, model_version)) is None:
            return lambda _ok: None
        cfg = store.read_config() if hasattr(store, "read_config") else None
        update_active = _should_mount_active_clusters(store, tbl, model_version)
        bridge_sql = _build_bridge_resolution_sql(con, tbl, br_uid, br_src, cand_cids, action, target_cid, cfg)
        target_pq, existing_rels = _resolve_bridge_target_parquet(con, store, tbl, model_version, cfg)
        finalize = _snapshot_bridge_clusters_state(con, store, tbl, target_pq, existing_rels, update_active=update_active)
        try:
            mount_target = "clusters" if update_active else tbl
            store.write_parquet_atomic(bridge_sql, target_pq, con=con, mount_view_as=mount_target)
            _remount_sibling_cluster_views(con, store, target_pq, mount_target, existing_rels)
        except Exception:
            with contextlib.suppress(Exception):
                con.close()
            finalize(False)
            raise
        return finalize
    finally:
        with contextlib.suppress(Exception):
            con.close()


def _resolve_store_model_version(store: Any, cfg: Mapping[str, Any] | None = None) -> str | None:
    with contextlib.suppress(Exception):
        if callable(gm := getattr(store, "get_active_or_latest_model", None)):
            if (mv := gm()) is not None and mv.version:
                return str(mv.version)
        elif hasattr(store, "get_sqlite_session"):
            with store.get_sqlite_session() as session:
                if (mv := session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True))) or session.scalar(select(ModelVersion).order_by(ModelVersion.created_at.desc()))) is not None and mv.version:
                    return str(mv.version)
    if cfg and (av := str(cfg.get("active_model_version") or "").strip()):
        return canonical_model_version_id(av)
    return None


def _matched_version_part(files: Sequence[Path], root: Path, v_tags: set[str]) -> str | None:
    for f in files:
        for pt in f.relative_to(root).parts[:-1]:
            if pt in v_tags and re.match(r"^v\d+$", pt):
                return pt
    return None


def _scope_versioned_parquets(c_pqs: list[Path], root: Path, v_tags: set[str], req_ver: Any, model_version: str) -> tuple[list[Path], str]:
    v_sc = [f for f in c_pqs if not v_tags.isdisjoint(f.relative_to(root).parts[:-1])]
    if not v_sc:
        return c_pqs, model_version
    if not req_ver and (mv := _matched_version_part(v_sc, root, v_tags)):
        model_version = mv
    return v_sc, model_version


def _latest_scored_version_files(all_sc: list[Path], sc_root: Path, v_tags: set[str], params: dict[str, Any], model_version: str) -> tuple[list[Path], str]:
    if any(not v_tags.isdisjoint(f.relative_to(sc_root).parts[:-1]) for f in all_sc):
        return _scope_versioned_parquets(all_sc, sc_root, v_tags, params.get("model_version"), model_version)
    v_map: dict[str, list[Path]] = {}
    for f in all_sc:
        if hit := next((pt for pt in f.relative_to(sc_root).parts[:-1] if re.match(r"^v\d+$", pt)), None):
            v_map.setdefault(hit, []).append(f)
    if not v_map:
        return all_sc, model_version
    latest_v = max(v_map, key=lambda t: int(m.group(0)) if (m := re.search(r"\d+", t)) else -1)
    if not params.get("model_version"):
        model_version = latest_v
    return v_map[latest_v], model_version


def _discover_custom_scored_dir(custom_dir: Any, v_tags: set[str], req_ver: Any, model_version: str) -> tuple[list[Path] | None, str]:
    cd = Path(custom_dir)
    if not cd.is_dir():
        return ([cd] if cd.is_file() and su.is_valid_parquet(cd) else None), model_version
    if not (c_pqs := _valid_parquet_paths([cd])):
        return None, model_version
    return _scope_versioned_parquets(c_pqs, cd, v_tags, req_ver, model_version)


def _discover_pairs_root_scored(pairs_root: Path, cfg: Mapping[str, Any], v_tags: set[str], params: dict[str, Any], model_version: str) -> tuple[list[Path] | None, str]:
    act_h = cfg.get("active_blocking_hash")
    act_dir = (pairs_root / str(act_h) / "scored") if act_h else None
    sc_root = act_dir if (act_dir and act_dir.is_dir()) else pairs_root
    raw_glob = sc_root.glob("**/*.parquet") if sc_root == act_dir else pairs_root.glob("**/scored/**/*.parquet")
    if not (all_sc := _filter_valid_parquet_iter(raw_glob)):
        return None, model_version
    return _latest_scored_version_files(all_sc, sc_root, v_tags, params, model_version)


def _discover_job_scored_input(ctx: JobContext, cfg: dict[str, Any], params: dict[str, Any], model_version: str) -> tuple[list[Path] | None, str]:
    base_dir: Path | None = getattr(ctx.store, "_in_memory_base_dir", None) if getattr(ctx.store, "in_memory", False) else getattr(ctx.store, "project_dir", None)
    pairs_root: Path | None = (base_dir / "pairs") if base_dir is not None else None
    req_ver = params.get("model_version")
    resolved_ver = str(req_ver) if req_ver else (_resolve_store_model_version(ctx.store, cfg) or (model_version if model_version and model_version != "v0001" else None))
    model_version = resolved_ver or model_version or "v0001"
    v_tags = {canonical_model_version_id(v) for v in _model_version_variants(resolved_ver)} if resolved_ver else set()
    scored_input: list[Path] | None = None
    if custom_dir := (params.get("scored_pairs_dir") or params.get("scored_dir") or cfg.get("scored_pairs_dir") or cfg.get("scored_dir")):
        scored_input, model_version = _discover_custom_scored_dir(custom_dir, v_tags, req_ver, model_version)
    if scored_input is None and pairs_root is not None and pairs_root.is_dir():
        scored_input, model_version = _discover_pairs_root_scored(pairs_root, cfg, v_tags, params, model_version)
    return scored_input, model_version


def _auto_tune_cluster_threshold(  # noqa: C901  # ponytail: split when next touched
    con: duckdb.DuckDBPyConnection, ctx: JobContext, scored_input: list[Path] | None, threshold: float, method: str, ties_method: str, input_tables_list: list[str] | None, is_link_only: bool
) -> tuple[float, ClusterSummary | None]:
    summary: ClusterSummary | None = None
    try:
        eval_tbl: str | None = None
        if scored_input:
            con.execute(f'CREATE OR REPLACE TEMP VIEW "_fused_scored_eval" AS {su.project_select_sql(con, f"read_parquet([{', '.join(su.sql_str(p) for p in scored_input)}], union_by_name=true)", is_table=False)}')
            eval_tbl = "_fused_scored_eval"
        elif su.table_exists(con, "scored_pairs"):
            eval_tbl = "scored_pairs"
        cfg = ctx.store.read_config() if hasattr(ctx.store, "read_config") else None
        root_tc = (ctx.params or {}).get("truth_col") or (ctx.params or {}).get("truth_column")
        if eval_tbl and (truth_info := resolve_truth_table_and_col(con, ctx.store, truth_col=root_tc, cfg=cfg)) is not None:
            t_tbl, _, t_col = truth_info
            eff_lt = (
                "link_only"
                if is_link_only
                else (su.resolve_link_type(dict(cfg), max(1, len(input_tables_list or ()) or len(su.resolve_input_tables(con, cfg)) or len(cfg.get("sources") or ()) or 2)) if isinstance(cfg, Mapping) and cfg.get("link_mode") else None)
            )
            opt_tw = float(compute_pairwise_truth_metrics(con, eval_tbl, t_tbl, t_col, threshold_weight=threshold, link_type=eff_lt, cfg=cfg).get("optimal_threshold_weight", threshold))
            if is_link_only or su.count_table_rows(con, t_tbl, ctx.store) > 25_000:
                threshold = opt_tw
            else:
                best_b3, best_cut = -1.0, opt_tw
                for c_tw in (opt_tw, opt_tw + 1.0, opt_tw + 2.0, opt_tw + 3.0):
                    pr = cluster_predictions(con=con, scored_dir=scored_input, threshold_match_weight=c_tw, output_table="_fused_cluster_probe", method=method, ties_method=ties_method, input_tables=input_tables_list, ctx=ctx, cfg=cfg)
                    if (b3_f1 := compute_bcubed_metrics(con, "_fused_cluster_probe", t_tbl, t_col, cfg=cfg)["b3_f1"]) > best_b3:
                        best_b3, best_cut, summary = b3_f1, c_tw, pr
                        su.drop_rel(con, "clusters")
                        con.execute('CREATE OR REPLACE TABLE "clusters" AS SELECT cluster_id, unique_id FROM "_fused_cluster_probe"')
                threshold = best_cut
    except Exception as exc:
        if type(exc).__name__ in ("JobCancelledException", "InterruptException") or ctx.is_cancelled():
            raise
        summary = None
        logger.warning("Auto-threshold tuning failed, falling back to threshold=%s: %s", threshold, exc)
    finally:
        for t in ("_fused_cluster_probe", "_fused_scored_eval"):
            su.drop_rel(con, t)
    return threshold, summary


def run_cluster_job(ctx: JobContext) -> None:
    ctx.check_cancelled()
    params = ctx.params or {}
    t_val = params.get("threshold") if params.get("threshold") is not None else params.get("threshold_match_weight", 0.0)
    threshold, ties_method = float(t_val if t_val is not None else 0.0), str(params.get("ties_method", "lowest_id"))
    ctx.report_progress(0, 100, eta_s=10)
    ctx.check_cancelled()
    con = ctx.get_duckdb_cursor()
    try:
        cfg = ctx.store.read_config() if hasattr(ctx.store, "read_config") else {}
        req_mv = params.get("model_version")
        model_version = str(req_mv) if req_mv else (_resolve_store_model_version(ctx.store, cfg) or "v0001")
        scored_input, model_version = _discover_job_scored_input(ctx, cfg, params, model_version)
        t0, in_list = time.perf_counter(), (list(in_map.values()) if (in_map := su.resolve_input_tables(con, cfg)) else None)
        is_link_only = su.resolve_link_type(cfg or {}, len(in_list or ())) == "link_only"
        method = str(params["method"]) if params.get("method") else ("single_best_links" if is_link_only else "connected_components")
        should_auto = bool(af) if (af := params.get("auto_threshold")) is not None else params.get("threshold") is None and params.get("threshold_match_weight") is None
        threshold, summary = _auto_tune_cluster_threshold(con, ctx, scored_input, threshold, method, ties_method, in_list, is_link_only) if should_auto else (threshold, None)
        if summary is None or not su.table_exists(con, "clusters"):
            summary = cluster_predictions(con=con, scored_dir=scored_input, threshold_match_weight=threshold, output_table="clusters", method=method, ties_method=ties_method, input_tables=in_list, ctx=ctx, cfg=cfg)
        ctx.record_checkpoint("cluster", "0", "clusters", summary.total_clusters, int((time.perf_counter() - t0) * 1000))
        ctx.report_progress(50, 100, eta_s=5)
        ctx.check_cancelled()
        t1 = time.perf_counter()
        root_tc = params.get("truth_col") or params.get("truth_column") or cfg.get("truth_col") or cfg.get("truth_column")
        hb_raw = params.get("hairball_node_cutoff")
        hb_cutoff = int(hb_raw) if hb_raw is not None else HAIRBALL_NODE_LIMIT
        metrics = compute_cluster_graph_metrics(con=con, clusters_table="clusters", scored_dir=scored_input, threshold_match_weight=threshold, truth_col=root_tc, hairball_node_cutoff=hb_cutoff, cfg=cfg)
        ctx.record_checkpoint("graph_metrics", "0", "metrics", metrics.total_clusters, int((time.perf_counter() - t1) * 1000))
        ctx.report_progress(80, 100, eta_s=2)
        ctx.check_cancelled()
        t2 = time.perf_counter()
        persist_clusters(store=ctx.store, model_version=model_version, clusters_table="clusters", metrics=metrics, con=con, threshold_weight=threshold, hairball_node_cutoff=hb_cutoff)
        ctx.record_checkpoint("persist", "0", f"clusters_{model_version}", summary.total_clusters, int((time.perf_counter() - t2) * 1000))
        ctx.report_progress(100, 100, eta_s=0)
    finally:
        con.close()
