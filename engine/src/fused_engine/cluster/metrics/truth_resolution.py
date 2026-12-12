"""Cluster summary dataclasses, truth-column discovery/cardinality guards, and UID qualification helpers."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _configured_source_canon_map, _strip_src_pfx
from fused_engine.sqlutil.identifiers import injective_uid_sql

if TYPE_CHECKING:
    from collections.abc import Sequence

    import duckdb

    from fused_engine.storage.store import ProjectStore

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
    t_ident = su.escape_identifier(tbl_name)
    cols_map: dict[str, str] = {}
    with contextlib.suppress(Exception):
        cols_map = {c.lower(): c for c in su.describe_cols(con, tbl_name)}
    uid_col = cols_map.get("unique_id") or cols_map.get("id") or "unique_id"
    q_uid = su.escape_identifier(uid_col)
    if "source_dataset" in cols_map:
        q_src = su.escape_identifier(cols_map["source_dataset"])
        key_expr = injective_uid_sql(q_uid, q_src)
    else:
        key_expr = q_uid
    h_rows = con.execute(
        f"WITH sizes AS (SELECT cluster_id, COUNT(DISTINCT {key_expr}) AS sz FROM {t_ident} GROUP BY cluster_id) SELECT sz, COUNT(*)::INT FROM sizes GROUP BY sz ORDER BY sz"  # noqa: S608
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


def _source_truth_col_map(eff_cfg: Mapping[str, Any]) -> dict[str, str]:
    src_cfg: dict[str, str] = {}
    for s in eff_cfg.get("sources", []):
        if not isinstance(s, Mapping) or not s.get("truth_col"):
            continue
        tc_val = str(s["truth_col"])
        for k in ("name", "alias", "table"):
            if isinstance(sv := s.get(k), str) and sv.strip():
                src_cfg.setdefault(_strip_src_pfx(sv.strip()).lower(), tc_val)
                src_cfg.setdefault(sv.strip().lower(), tc_val)
    return src_cfg


def _resolve_single_truth_entry(
    con: Any,
    src_name: str,
    tbl_name: str,
    eff_cfg: Mapping[str, Any],
    src_cfg: Mapping[str, str],
    root_t: Any,
    src_canon_map: Mapping[str, str],
) -> tuple[str, str, str, str] | None:
    cols: list[str] = []
    with contextlib.suppress(Exception):
        cols = su.describe_cols(con, tbl_name)
    cfg_t = src_cfg.get(src_name.lower()) or src_cfg.get(_strip_src_pfx(src_name).lower())
    if not cols or cfg_t == "__none__" or (not cfg_t and root_t == "__none__"):
        return None
    raw_s = _strip_src_pfx(src_name)
    canon_src = src_canon_map.get(raw_s.lower(), raw_s)
    uid_col = su.resolve_unique_id_col(con, tbl_name, cfg=eff_cfg, source_name=canon_src)
    lower_map = {c.lower(): c for c in cols}
    t_cand = cfg_t or root_t
    if t_cand and str(t_cand).lower() in lower_map:
        return (canon_src, tbl_name, uid_col, lower_map[str(t_cand).lower()])
    if hit := next((lower_map[c] for c in su.TRUTH_COL_CANDIDATES if c in lower_map), None):
        return (canon_src, tbl_name, uid_col, hit)
    return None


def _resolve_all_truth_entries(
    con: Any, store: ProjectStore, truth_col: str | None = None, cfg: Mapping[str, Any] | None = None
) -> list[tuple[str, str, str, str]]:
    eff_cfg = cfg if cfg is not None else store.read_config()
    root_t = truth_col or eff_cfg.get("truth_col") or eff_cfg.get("truth_column")
    src_canon_map = _configured_source_canon_map(eff_cfg)
    src_cfg = _source_truth_col_map(eff_cfg)
    res: list[tuple[str, str, str, str]] = []
    for src_name, tbl_name in _resolve_cfg_input_tables(con, eff_cfg).items():
        entry = _resolve_single_truth_entry(con, src_name, tbl_name, eff_cfg, src_cfg, root_t, src_canon_map)
        if entry is not None:
            res.append(entry)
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
