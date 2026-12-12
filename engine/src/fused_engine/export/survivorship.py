"""DuckDB enriched-cluster views, streaming golden-record preview, and chunked materialization."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _clusters_uid_sql, _configured_source_canon_map
from fused_engine.cluster.runner import resolve_clusters_uid_col
from fused_engine.schemas.project_config import SurvivorshipConfig
from fused_engine.storage.store import find_scored_source_for_con

from .clusters import _resolve_export_clusters_table, is_multisource_clusters
from .survivorship_rules import _fd_temp_tables, _json_safe, _load_batch_fd_indices
from .survivorship_rules import parse_survivorship_config as parse_survivorship_config
from .survivorship_rules import resolve_cluster_golden_record as resolve_cluster_golden_record
from .survivorship_rules import resolve_golden_record_fd_mpd as resolve_golden_record_fd_mpd

if TYPE_CHECKING:
    from collections.abc import Sequence

_SURVIVORSHIP_META_COLS = frozenset(
    {"cluster_id", "unique_id", "source_dataset", "min_weight", "max_weight", "mean_weight"}
)
_GOLDEN_CHUNK_CLUSTERS = 1_000


def _survivorship_meta_cols(uid_col: str | None = None) -> frozenset[str]:
    return _SURVIVORSHIP_META_COLS | {uid_col.lower()} if uid_col else _SURVIVORSHIP_META_COLS


def _deterministic_cluster_order_sql(cols: Sequence[str], uid_col: str = "unique_id") -> str:
    low = {c.lower(): c for c in cols}
    keys = list(dict.fromkeys(("cluster_id", "source_dataset", uid_col.lower(), "unique_id")))
    order_cols = [su.escape_identifier(low[k]) for k in keys if k in low]
    return f" ORDER BY {', '.join(order_cols)}" if order_cols else ""


def _group_cluster_rows(
    cur: Any, tbl: str, cluster_ids: Sequence[str], *, uid_col: str = "unique_id"
) -> tuple[list[str], list[str], dict[str, list[dict[str, Any]]]]:
    cols = su.describe_cols(cur, tbl)
    meta_cols = _survivorship_meta_cols(uid_col)
    attr_cols = [c for c in cols if c.lower() not in meta_cols]
    if not cluster_ids:
        return cols, attr_cols, {}
    q_cols = ", ".join(su.escape_identifier(c) for c in cols)
    order_sql = _deterministic_cluster_order_sql(cols, uid_col=uid_col)
    in_sql = ", ".join(su.sql_str(cid) for cid in cluster_ids)
    raw_rows = cur.execute(
        f"SELECT {q_cols} FROM {su.escape_identifier(tbl)} WHERE CAST(cluster_id AS VARCHAR) IN ({in_sql}){order_sql}"  # noqa: S608
    ).fetchall()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for raw in raw_rows:
        row = dict(zip(cols, raw, strict=True))
        cid = str(row.get("cluster_id") if row.get("cluster_id") is not None else "")
        grouped.setdefault(cid, []).append(row)
    return cols, attr_cols, grouped


def _available_sources_from_cfg_and_table(
    cur: Any, cfg: Mapping[str, Any], tbl: str | None, cols: Sequence[str]
) -> list[str]:
    seen: list[str] = []
    for src in cfg.get("sources") or ():
        if isinstance(src, Mapping) and (name := str(src.get("name") or "").strip()) and name not in seen:
            seen.append(name)
    src_col = next((c for c in cols if c.lower() == "source_dataset"), None)
    if tbl is not None and src_col is not None:
        q_src = su.escape_identifier(src_col)
        for (val,) in cur.execute(
            f"SELECT DISTINCT {q_src} FROM {su.escape_identifier(tbl)} WHERE {q_src} IS NOT NULL ORDER BY 1"  # noqa: S608
        ).fetchall():
            if (ds := str(val).strip()) and ds not in seen:
                seen.append(ds)
    return seen


def _resolve_survivorship_input_tables(cur: Any, cfg: Mapping[str, Any]) -> dict[str, str]:
    input_tables = su.resolve_input_tables(cur, {**cfg, "link_mode": "link_and_dedupe"})
    for s in cfg.get("sources") or ():
        if not isinstance(s, Mapping) or not (sn := str(s.get("name") or "").strip()) or sn in input_tables:
            continue
        raw_t = str(s.get("table") or "").strip()
        if hit := next((c for c in (f"norm_{sn}", f"src_{sn}", raw_t, sn) if c and su.table_exists(cur, c)), None):
            input_tables[sn] = hit
    return input_tables


def _clusters_has_prefixed_uids(
    cur: Any, tbl: str, uid_col: str, input_tables: Mapping[str, str], src_canon_map: Mapping[str, str]
) -> bool:
    if len(input_tables) <= 1:
        return False
    pfxs = sorted(
        {su.canonical_source_name(k.lower()) for k in input_tables} | {v.lower() for v in src_canon_map.values()}
    )
    if not pfxs:
        return False
    in_sql = ", ".join(su.sql_str(p) for p in pfxs)
    q_uid = f"CAST({su.escape_identifier(uid_col)} AS VARCHAR)"
    q_tbl = su.escape_identifier(tbl)
    pfx_sql = f"LOWER(regexp_replace(TRIM(split_part({q_uid}, ':', 1)), '^(?:norm_)?(?:src_)?', '', 'i'))"
    return (
        cur.execute(
            f"SELECT 1 FROM {q_tbl} WHERE strpos({q_uid}, ':') > 0 AND {pfx_sql} IN ({in_sql}) LIMIT 1"  # noqa: S608
        ).fetchone()
        is not None
    )


def _clusters_use_composite_keys(
    cur: Any, tbl: str, cfg: Mapping[str, Any], scored_src: str | None, input_tables: Mapping[str, str], uid_col: str
) -> bool:
    if is_multisource_clusters(cur, tbl, cfg, scored_src=scored_src):
        return True
    if _clusters_has_prefixed_uids(cur, tbl, uid_col, input_tables, _configured_source_canon_map(cfg)):
        return True
    if cfg.get("link_mode") is not None and su.normalize_link_mode(cfg.get("link_mode")) in ("dedupe", "dedupe_only"):
        return False
    return False


def _build_source_enrich_branches(
    cur: Any,
    cfg: Mapping[str, Any],
    input_tables: Mapping[str, str],
    *,
    use_comp: bool,
    src_canon_map: Mapping[str, str],
    meta_cols: frozenset[str] = _SURVIVORSHIP_META_COLS,
) -> tuple[list[str], list[str]]:
    branches: list[str] = []
    all_attrs: list[str] = []
    seen_attrs: set[str] = set()
    for src_ord, (src_name, src_tbl) in enumerate(input_tables.items()):
        s_cols = su.describe_cols(cur, src_tbl)
        s_uid = su.resolve_unique_id_col(cur, src_tbl, cfg=cfg, source_name=src_name)
        canon_src = src_canon_map.get(su.canonical_source_name(src_name.lower()), src_name)
        s_key = (
            f"{su.sql_str(canon_src.lower())} || ':' || CAST(s.{su.escape_identifier(s_uid)} AS VARCHAR)"
            if use_comp
            else f"CAST(s.{su.escape_identifier(s_uid)} AS VARCHAR)"
        )
        s_attrs = [
            c for c in s_cols if not c.startswith("__") and c.lower() not in meta_cols and c.lower() != s_uid.lower()
        ]
        for c in s_attrs:
            if c.lower() not in seen_attrs:
                seen_attrs.add(c.lower())
                all_attrs.append(c)
        attr_sql = (", " + ", ".join(f"s.{su.escape_identifier(c)}" for c in s_attrs)) if s_attrs else ""
        branches.append(
            f"SELECT {s_key} AS __fuse_jkey, {src_ord}::INT AS __fuse_src_ord, {su.sql_str(canon_src)} AS __fuse_src_ds{attr_sql} FROM {su.escape_identifier(src_tbl)} s"  # noqa: S608
        )
    return branches, all_attrs


@contextmanager
def _enriched_clusters_relation(cur: Any, store: Any, tbl: str, cfg: Mapping[str, Any], raw_mv: Any = None) -> Any:
    raw_cols = su.describe_cols(cur, tbl)
    uid_col = resolve_clusters_uid_col(cur, tbl, cfg)
    meta_cols = _survivorship_meta_cols(uid_col)
    if any(c.lower() not in meta_cols for c in raw_cols):
        yield tbl, uid_col
        return
    input_tables = _resolve_survivorship_input_tables(cur, cfg)
    if not input_tables:
        yield tbl, uid_col
        return
    scored_src = find_scored_source_for_con(cur, store, str(raw_mv) if raw_mv else None, fallback_any=not raw_mv)
    use_comp = _clusters_use_composite_keys(cur, tbl, cfg, scored_src, input_tables, uid_col)
    src_canon_map = _configured_source_canon_map(cfg) if use_comp else {}
    branches, all_attrs = _build_source_enrich_branches(
        cur, cfg, input_tables, use_comp=use_comp, src_canon_map=src_canon_map, meta_cols=meta_cols
    )
    if not all_attrs:
        yield tbl, uid_col
        return
    low = {c.lower(): c for c in raw_cols}
    c_join_key = _clusters_uid_sql(
        set(low), alias="c", is_ms=use_comp, source_canon_map=src_canon_map, lower_pfx=True, uid_col=uid_col
    )
    src_expr = (
        f"COALESCE(c.{su.escape_identifier(low['source_dataset'])}, s.__fuse_src_ds)"
        if "source_dataset" in low
        else "s.__fuse_src_ds"
    )
    dedup_cols = ", ".join(["__fuse_jkey", "__fuse_src_ds", *(su.escape_identifier(c) for c in all_attrs)])
    attr_proj = ", ".join(f"s.{su.escape_identifier(c)}" for c in all_attrs)
    view_name = f"_fuse_enr_cl_{uuid.uuid4().hex[:8]}"
    q_view, q_tbl = su.escape_identifier(view_name), su.escape_identifier(tbl)
    cur.execute(
        f"CREATE OR REPLACE TEMP VIEW {q_view} AS "  # noqa: S608
        f"WITH src_union AS ({' UNION ALL BY NAME '.join(branches)}), "
        f"src_dedup AS (SELECT {dedup_cols} FROM src_union QUALIFY ROW_NUMBER() OVER (PARTITION BY __fuse_jkey ORDER BY __fuse_src_ord, __fuse_src_ds) = 1) "
        f"SELECT c.{su.escape_identifier(low.get('cluster_id', 'cluster_id'))} AS cluster_id, c.{su.escape_identifier(uid_col)}, {src_expr} AS source_dataset, {attr_proj} "
        f"FROM {q_tbl} c LEFT JOIN src_dedup s ON {c_join_key} = s.__fuse_jkey"
    )
    try:
        yield view_name, uid_col
    finally:
        with suppress(Exception):
            su.drop_rel(cur, view_name)


def preview_golden_records(
    cur: Any, store: Any, surv_cfg: SurvivorshipConfig, *, model_version: str | None = None, limit: int = 10
) -> dict[str, Any]:
    cfg = store.read_config() if store is not None else {}
    tbl = _resolve_export_clusters_table(cur, model_version)
    if tbl is None:
        return {
            "available_columns": [],
            "available_sources": _available_sources_from_cfg_and_table(cur, cfg, None, ()),
            "preview": [],
        }
    with _enriched_clusters_relation(cur, store, tbl, cfg, model_version) as (eff_tbl, uid_col):
        top_rows = cur.execute(
            f"SELECT CAST(cluster_id AS VARCHAR) AS cid FROM {su.escape_identifier(eff_tbl)} GROUP BY 1 ORDER BY CASE WHEN COUNT(*) > 1 THEN 0 ELSE 1 END, 1 LIMIT ?",  # noqa: S608
            [limit],
        ).fetchall()
        ordered_cids = [str(r[0] if r[0] is not None else "") for r in top_rows]
        cols, attr_cols, grouped = _group_cluster_rows(cur, eff_tbl, ordered_cids, uid_col=uid_col)
        with _fd_temp_tables(
            cur, eff_tbl, surv_cfg.fd_groups if ordered_cids else (), frozenset(attr_cols)
        ) as fd_tables:
            in_sql = ", ".join(su.sql_str(cid) for cid in ordered_cids)
            fd_indices = (
                _load_batch_fd_indices(cur, fd_tables, eff_tbl, f"CAST(cluster_id AS VARCHAR) IN ({in_sql})")
                if ordered_cids
                else {}
            )
            items: list[dict[str, Any]] = []
            for cid in ordered_cids:
                if recs := grouped.get(cid):
                    golden, conflicts = resolve_cluster_golden_record(recs, attr_cols, surv_cfg, fd_indices)
                    items.append(
                        {
                            "cluster_id": cid,
                            "cluster_size": len(recs),
                            "golden_record": _json_safe(golden),
                            "conflict_count": len(conflicts),
                            "conflicts": conflicts,
                        }
                    )
        return {
            "available_columns": attr_cols,
            "available_sources": _available_sources_from_cfg_and_table(cur, cfg, eff_tbl, cols),
            "preview": items,
        }


def _coerce_arrow_col(vals: list[Any]) -> list[Any]:
    types = {type(v) for v in vals if v is not None}
    if not types:
        return [None] * len(vals)
    if len(types) > 1 and not types <= {int, float}:
        return [None if v is None else str(v) for v in vals]
    return vals


def _insert_golden_batch(cur: Any, tmp_tbl: str, col_names: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    pydict = {c: _coerce_arrow_col([r.get(c) for r in rows]) for c in col_names}
    av = f"{tmp_tbl}_b_{uuid.uuid4().hex[:8]}"
    cur.register(av, pa.Table.from_pydict(pydict))
    try:
        sel = ", ".join(su.escape_identifier(c) for c in col_names)
        cur.execute(f"INSERT INTO {su.escape_identifier(tmp_tbl)} ({sel}) SELECT {sel} FROM {su.escape_identifier(av)}")  # noqa: S608
    finally:
        with suppress(Exception):
            cur.unregister(av)


def _create_empty_golden_temp_table(cur: Any, eff_tbl: str, attr_cols: Sequence[str], include_audit: bool) -> str:
    tmp_tbl = f"_fuse_golden_{uuid.uuid4().hex[:8]}"
    parts = [
        "CAST(NULL AS VARCHAR) AS cluster_id",
        "CAST(0 AS BIGINT) AS cluster_size",
        *(su.escape_identifier(c) for c in attr_cols),
    ]
    if include_audit:
        parts.extend(
            [
                "CAST(0 AS BIGINT) AS conflict_count",
                "CAST(NULL AS VARCHAR) AS conflicted_columns",
                "CAST(NULL AS VARCHAR) AS conflict_audit_json",
            ]
        )
    cur.execute(
        f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(tmp_tbl)} AS SELECT {', '.join(parts)} FROM {su.escape_identifier(eff_tbl)} WHERE FALSE"  # noqa: S608
    )
    return tmp_tbl


def _insert_golden_singletons_sql(
    cur: Any, tmp_tbl: str, eff_tbl: str, base_tbl: str, attr_cols: Sequence[str], include_audit: bool
) -> int:
    q_tmp, q_eff, q_base = su.escape_identifier(tmp_tbl), su.escape_identifier(eff_tbl), su.escape_identifier(base_tbl)
    attr_sel = [f"e.{su.escape_identifier(c)}" for c in attr_cols]
    audit_sel = (
        ["0::BIGINT AS conflict_count", "''::VARCHAR AS conflicted_columns", "'[]'::VARCHAR AS conflict_audit_json"]
        if include_audit
        else []
    )
    sel = ", ".join(
        [
            "COALESCE(CAST(e.cluster_id AS VARCHAR), '') AS cluster_id",
            "1::BIGINT AS cluster_size",
            *attr_sel,
            *audit_sel,
        ]
    )
    cur.execute(
        f"INSERT INTO {q_tmp} "  # noqa: S608
        f"WITH sg AS (SELECT COALESCE(CAST(cluster_id AS VARCHAR), '') AS __cid FROM {q_base} GROUP BY 1 HAVING COUNT(*) = 1) "
        f"SELECT {sel} FROM {q_eff} e SEMI JOIN sg ON COALESCE(CAST(e.cluster_id AS VARCHAR), '') = sg.__cid"
    )
    cnt_row = cur.execute(f"SELECT COUNT(*) FROM {q_tmp}").fetchone()  # noqa: S608
    return int((cnt_row or [0])[0] or 0)


def _golden_order_suffix(work_cols: Sequence[str], uid_col: str) -> str:
    low = {c.lower(): c for c in work_cols}
    tie_cols = [
        su.escape_identifier(low[k])
        for k in dict.fromkeys(("source_dataset", uid_col.lower(), "unique_id"))
        if k in low
    ]
    return f", {', '.join(tie_cols)}" if tie_cols else ""


def _build_golden_work_table(
    cur: Any, eff_tbl: str, base_tbl: str, work_cols: Sequence[str], uid_col: str, *, only_multi: bool
) -> tuple[str, int]:
    work_tbl = f"_fuse_gwork_{uuid.uuid4().hex[:8]}"
    q_work, q_eff, q_base = (
        su.escape_identifier(work_tbl),
        su.escape_identifier(eff_tbl),
        su.escape_identifier(base_tbl),
    )
    q_cols = ", ".join(f"e.{su.escape_identifier(c)}" for c in work_cols)
    ord_suffix = _golden_order_suffix(work_cols, uid_col)
    if only_multi:
        src_cte = (
            f"WITH mc AS (SELECT COALESCE(CAST(cluster_id AS VARCHAR), '') AS __cid FROM {q_base} GROUP BY 1 HAVING COUNT(*) > 1) "  # noqa: S608
            f"SELECT DENSE_RANK() OVER (ORDER BY COALESCE(CAST(e.cluster_id AS VARCHAR), ''))::BIGINT AS __cid_rk, "
            f"COALESCE(CAST(e.cluster_id AS VARCHAR), '') AS __cid, {q_cols} "
            f"FROM {q_eff} e SEMI JOIN mc ON COALESCE(CAST(e.cluster_id AS VARCHAR), '') = mc.__cid"
        )
    else:
        src_cte = (
            f"SELECT DENSE_RANK() OVER (ORDER BY COALESCE(CAST(e.cluster_id AS VARCHAR), ''))::BIGINT AS __cid_rk, "  # noqa: S608
            f"COALESCE(CAST(e.cluster_id AS VARCHAR), '') AS __cid, {q_cols} FROM {q_eff} e"
        )
    cur.execute(f"CREATE OR REPLACE TEMP TABLE {q_work} AS {src_cte} ORDER BY __cid_rk{ord_suffix}")
    max_row = cur.execute(f"SELECT COALESCE(MAX(__cid_rk), 0) FROM {q_work}").fetchone()  # noqa: S608
    return work_tbl, int((max_row or [0])[0] or 0)


def _resolve_golden_chunk(
    cur: Any,
    work_tbl: str,
    work_cols: Sequence[str],
    attr_cols: Sequence[str],
    uid_col: str,
    surv_cfg: SurvivorshipConfig,
    fd_tables: Mapping[tuple[str, ...], tuple[str, tuple[Any, ...]]],
    lo: int,
    hi: int,
    include_audit: bool,
) -> tuple[list[dict[str, Any]], int]:
    q_cols = ", ".join(su.escape_identifier(c) for c in work_cols)
    ord_suffix = _golden_order_suffix(work_cols, uid_col)
    raw_rows = cur.execute(
        f"SELECT __cid, {q_cols} FROM {su.escape_identifier(work_tbl)} WHERE __cid_rk BETWEEN ? AND ? ORDER BY __cid_rk{ord_suffix}",  # noqa: S608
        [lo, hi],
    ).fetchall()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for raw in raw_rows:
        grouped.setdefault(str(raw[0]), []).append(dict(zip(work_cols, raw[1:], strict=True)))
    fd_indices = (
        _load_batch_fd_indices(cur, fd_tables, work_tbl, f"__cid_rk BETWEEN {lo} AND {hi}") if fd_tables else {}
    )
    batch_rows: list[dict[str, Any]] = []
    conflicted = 0
    for cid, recs in grouped.items():
        golden, conflicts = resolve_cluster_golden_record(recs, attr_cols, surv_cfg, fd_indices)
        row: dict[str, Any] = {"cluster_id": cid, "cluster_size": len(recs), **golden}
        if conflicts:
            conflicted += 1
        if include_audit:
            row["conflict_count"] = len(conflicts)
            row["conflicted_columns"] = ",".join(str(c["column"]) for c in conflicts)
            row["conflict_audit_json"] = json.dumps(
                conflicts, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
            )
        batch_rows.append(row)
    return batch_rows, conflicted


def _materialize_golden_records_temp(
    cur: Any, store: Any, raw_mv: Any, include_audit_override: Any, req_cols: Any
) -> tuple[str, dict[str, Any]]:
    tbl = _resolve_export_clusters_table(cur, str(raw_mv) if raw_mv else None)
    if tbl is None:
        raise ValueError("No clusters table available for golden-record export.")
    cfg = store.read_config() if store is not None else {}
    raw_surv = parse_survivorship_config(cfg)
    surv_cfg = raw_surv if raw_surv.enabled else SurvivorshipConfig()
    include_audit = surv_cfg.conflict_audit if include_audit_override is None else bool(include_audit_override)
    with _enriched_clusters_relation(cur, store, tbl, cfg, raw_mv) as (eff_tbl, uid_col):
        eff_cols = su.describe_cols(cur, eff_tbl)
        meta_cols = _survivorship_meta_cols(uid_col)
        attr_cols = [c for c in eff_cols if c.lower() not in meta_cols]
        if req_cols:
            req_set = {str(c).lower() for c in req_cols}
            attr_cols = [c for c in attr_cols if c.lower() in req_set]
        col_names = [
            "cluster_id",
            "cluster_size",
            *attr_cols,
            *(["conflict_count", "conflicted_columns", "conflict_audit_json"] if include_audit else []),
        ]
        tmp_tbl = _create_empty_golden_temp_table(cur, eff_tbl, attr_cols, include_audit)
        extra_work = [
            c for c in eff_cols if c.lower() in {"source_dataset", uid_col.lower(), "unique_id"} and c not in attr_cols
        ]
        work_cols = [*attr_cols, *extra_work]
        with _fd_temp_tables(cur, eff_tbl, surv_cfg.fd_groups, frozenset(attr_cols)) as fd_tables:
            total_clusters = (
                _insert_golden_singletons_sql(cur, tmp_tbl, eff_tbl, tbl, attr_cols, include_audit)
                if not fd_tables
                else 0
            )
            work_tbl, max_rk = _build_golden_work_table(cur, eff_tbl, tbl, work_cols, uid_col, only_multi=not fd_tables)
            conflicted_clusters = 0
            try:
                for lo in range(1, max_rk + 1, _GOLDEN_CHUNK_CLUSTERS):
                    hi = min(lo + _GOLDEN_CHUNK_CLUSTERS - 1, max_rk)
                    batch_rows, batch_conf = _resolve_golden_chunk(
                        cur, work_tbl, work_cols, attr_cols, uid_col, surv_cfg, fd_tables, lo, hi, include_audit
                    )
                    _insert_golden_batch(cur, tmp_tbl, col_names, batch_rows)
                    total_clusters += len(batch_rows)
                    conflicted_clusters += batch_conf
            finally:
                with suppress(Exception):
                    su.drop_rel(cur, work_tbl)
    meta = {
        "export_type": "golden_records",
        "conflict_audit_enabled": include_audit,
        "golden_clusters_count": total_clusters,
        "conflicted_clusters_count": conflicted_clusters,
        "survivorship_rules": surv_cfg.model_dump(mode="json"),
    }
    return tmp_tbl, meta
