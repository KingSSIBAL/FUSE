"""Cluster export views, intra-cluster weight CTEs, and export job entrypoints."""

from __future__ import annotations

import math
import uuid
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _clusters_uid_sql, _configured_source_canon_map, _qualify_uid_sql
from fused_engine.cluster.runner import resolve_clusters_uid_col
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import resolve_model_version, version_variants
from fused_engine.storage.store import find_scored_source_for_con

from .core import (
    EXCEL_MAX_DATA_ROWS,
    _exp_attr,
    export_to_csv,
    export_to_excel,
    export_to_parquet,
    resolve_export_destination,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from fused_engine.schemas.common import JobContext

_WEIGHT_COLS = frozenset({"min_weight", "max_weight", "mean_weight"})


def _resolve_versioned_export_table(cur: Any, prefix: str, default_table: str, raw_mv: Any) -> str:
    if not raw_mv:
        return default_table
    cands = [f"{prefix}_{v}" for v in version_variants(str(raw_mv))]
    if hit := next((t for t in cands if su.table_exists(cur, t)), None):
        return hit
    raise ValueError(f"No {prefix} table found for model_version {raw_mv!r} (checked: {', '.join(cands)})")


def _save_export_resolved_path(store: Any, job_id: str, resolved_path: Path) -> None:
    if not job_id or not hasattr(store, "get_sqlite_session"):
        return
    from fused_engine.storage.models import Job

    @retriable_uow()
    def _persist() -> None:
        with store.get_sqlite_session() as sess:
            if (job_obj := sess.get(Job, job_id)) is not None:
                job_obj.params_json = {**(job_obj.params_json or {}), "resolved_path": str(resolved_path)}
                sess.add(job_obj)
                sess.commit()

    _persist()


def _resolve_target_export_table(
    cur: Any, store: Any, p: Mapping[str, Any]
) -> tuple[str, str | None, dict[str, Any], dict[str, Any] | None]:
    from .imputation import _materialize_posterior_mi_temp
    from .survivorship import _materialize_golden_records_temp

    exp_type, raw_mv = p.get("export_type"), p.get("model_version")
    if exp_type == "golden_records":
        tmp_tbl, meta = _materialize_golden_records_temp(
            cur, store, raw_mv, p.get("include_conflict_audit"), p.get("columns")
        )
        return tmp_tbl, tmp_tbl, meta, None
    if exp_type == "posterior_mi":
        raw_m = p.get("mi_imputations")
        tmp_tbl, pooled, meta = _materialize_posterior_mi_temp(cur, store, raw_mv, 20 if raw_m is None else int(raw_m))
        return tmp_tbl, tmp_tbl, meta, pooled
    if p.get("table_name"):
        target_table = str(p["table_name"])
    elif exp_type == "labels":
        target_table = "labels"
    elif exp_type == "pairs":
        target_table = _resolve_versioned_export_table(cur, "scored", "scored_pairs", raw_mv)
    elif exp_type in (None, "clusters", "excel"):
        target_table = _resolve_versioned_export_table(cur, "clusters", "clusters", raw_mv)
    else:
        target_table = str(exp_type)
    return su.resolve_active_clusters_table(cur, target_table) or target_table, None, {}, None


def _dispatch_export_format(fmt: str, exp_type: Any, base_kw: dict[str, Any], p: Mapping[str, Any]) -> Path:
    default_san = True
    if fmt in ("excel", "xlsx") or str(exp_type or "").lower() == "excel":
        return export_to_excel(**base_kw, sanitize_formulas=bool(p.get("sanitize_formulas", default_san)))
    if fmt in ("csv", "tsv"):
        return export_to_csv(
            **base_kw,
            sanitize_formulas=bool(p.get("sanitize_formulas", default_san)),
            delimiter="\t" if fmt == "tsv" else ",",
        )
    if fmt == "parquet":
        san_pq = bool(p.get("sanitize_formulas", exp_type in ("golden_records", "posterior_mi")))
        return export_to_parquet(**base_kw, sanitize_formulas=san_pq)
    raise ValueError(f"Unsupported export format: {p.get('format')}")


def run_export_job(ctx: JobContext) -> Path:
    from .imputation import _write_rubin_pooled_sidecar

    store, p = ctx.store, ctx.params
    exp_type, raw_mv = p.get("export_type"), p.get("model_version")
    ctx.report_progress(0, 100)
    cur = ctx.get_duckdb_cursor()
    tmp_tbl: str | None = None
    try:
        dest = resolve_export_destination(p["destination_path"], store)
        fmt = str(p.get("format") or "parquet").lower()
        actual_table, tmp_tbl, lineage_meta, rubin_pooled = _resolve_target_export_table(cur, store, p)
        ctx.report_progress(30, 100)
        base_kw: dict[str, Any] = {
            "destination_path": dest,
            "store": store,
            "con": cur,
            "table_name": actual_table,
            "columns": None if exp_type in ("golden_records", "posterior_mi") else p.get("columns"),
            "where_clause": p.get("where_clause"),
            "skip_excel_count_check": bool(p.get("_excel_count_checked", False)),
            "model_version": raw_mv,
            "prevalidated_dest": True,
            "lineage_metadata": lineage_meta or None,
        }
        out = _dispatch_export_format(fmt, exp_type, base_kw, p)
        if rubin_pooled is not None:
            _write_rubin_pooled_sidecar(out, rubin_pooled)
        _save_export_resolved_path(store, str(getattr(ctx, "job_id", "") or ""), out)
        with suppress(Exception):
            store.mark_stage_done("export")
        ctx.report_progress(100, 100)
        return out
    finally:
        if tmp_tbl is not None:
            with suppress(Exception):
                su.drop_rel(cur, tmp_tbl)
        with suppress(Exception):
            cur.close()


def _scored_source_has_multiple_datasets(con: Any, scored_src: str | None) -> bool:
    if not scored_src:
        return False
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    if is_tbl and not su.table_exists(con, scored_src):
        return False
    sp_cols = {c.lower() for c in su.describe_cols(con, scored_src, is_table=is_tbl)}
    if not ({"source_dataset_l", "source_dataset_r"} <= sp_cols):
        return False
    sl_c = "LOWER(regexp_replace(TRIM(CAST(source_dataset_l AS VARCHAR)), '^(norm_|src_)', '', 'i'))"
    sr_c = "LOWER(regexp_replace(TRIM(CAST(source_dataset_r AS VARCHAR)), '^(norm_|src_)', '', 'i'))"
    if con.execute(f"SELECT 1 FROM {scored_src} WHERE {sl_c} != {sr_c} LIMIT 1").fetchone() is not None:  # noqa: S608
        return True
    return (
        con.execute(
            f"SELECT 1 FROM {scored_src} WHERE {sl_c} != (SELECT {sl_c} FROM {scored_src} LIMIT 1) LIMIT 1"  # noqa: S608
        ).fetchone()
        is not None
    )


def is_multisource_clusters(
    con: Any, clusters_tbl: str, cfg: Mapping[str, Any] | None, *, scored_src: str | None = '"scored_pairs"'
) -> bool:
    if "source_dataset" in {c.lower() for c in su.describe_cols(con, clusters_tbl)}:
        return True
    eff_cfg = dict(cfg) if cfg else {}
    if sources := (eff_cfg.get("sources") or []):
        return su.resolve_link_type(eff_cfg, len(sources)) != "dedupe_only"
    if eff_cfg and su.normalize_link_mode(eff_cfg.get("link_mode")) in ("dedupe", "dedupe_only"):
        return False
    return _scored_source_has_multiple_datasets(con, scored_src)


def scored_pair_info(
    con: Any,
    use_composite: bool,
    *,
    scored_src: str | None = '"scored_pairs"',
    preferred_uid: str | None = None,
    source_canon_map: Mapping[str, str] | None = None,
) -> tuple[list[str], str, str, str] | None:
    if not scored_src:
        return None
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    if is_tbl and not su.table_exists(con, scored_src):
        return None
    p_cols = su.describe_cols(con, scored_src, is_table=is_tbl)
    lmap = {c.lower(): c for c in p_cols}
    uid_l = su.resolve_pair_id_col(p_cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    uid_r = su.resolve_pair_id_col(p_cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    ql, qr = f"s.{su.escape_identifier(uid_l)}", f"s.{su.escape_identifier(uid_r)}"
    if use_composite and "source_dataset_l" in lmap and "source_dataset_r" in lmap:
        sl, sr = (
            f"s.{su.escape_identifier(lmap['source_dataset_l'])}",
            f"s.{su.escape_identifier(lmap['source_dataset_r'])}",
        )
        return (
            p_cols,
            scored_src,
            _qualify_uid_sql(ql, sl, source_canon_map, lower_pfx=True),
            _qualify_uid_sql(qr, sr, source_canon_map, lower_pfx=True),
        )
    return p_cols, scored_src, f"CAST({ql} AS VARCHAR)", f"CAST({qr} AS VARCHAR)"


def _validate_threshold_sql(threshold_sql: str) -> str:
    tok = threshold_sql.strip()
    if tok == "?":
        return tok
    try:
        val = float(tok)
    except ValueError as exc:
        raise ValueError(f"threshold_sql must be '?' or a finite numeric literal, got {threshold_sql!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"threshold_sql must be finite, got {threshold_sql!r}.")
    return repr(val)


def intra_cluster_weights_cte_sql(sp_info: tuple[list[str], str, str, str], threshold_sql: str) -> str:
    _, sp_ref, sp_l, sp_r = sp_info
    th_sql = _validate_threshold_sql(threshold_sql)
    mw_expr = "TRY_CAST(s.match_weight AS DOUBLE)"
    return (
        f"intra_edges AS (SELECT m1.cluster_id, LEAST({sp_l}, {sp_r}) AS u_a, GREATEST({sp_l}, {sp_r}) AS u_b, MAX({mw_expr})::DOUBLE AS edge_weight "  # noqa: S608
        f"FROM {sp_ref} s JOIN members m1 ON {sp_l} = m1.uid JOIN members m2 ON {sp_r} = m2.uid AND m1.cluster_id = m2.cluster_id "
        f"WHERE s.match_weight IS NOT NULL AND isfinite({mw_expr}) AND {mw_expr} >= {th_sql} AND {sp_l} != {sp_r} GROUP BY 1, 2, 3), "
        f"edge_counts AS (SELECT cluster_id, COUNT(*)::DOUBLE AS edge_cnt, ROUND(MIN(edge_weight), 4)::DOUBLE AS min_weight, ROUND(MAX(edge_weight), 4)::DOUBLE AS max_weight, ROUND(AVG(edge_weight), 4)::DOUBLE AS mean_weight FROM intra_edges GROUP BY cluster_id)"
    )


@retriable_uow()
def _lookup_export_model_threshold(store: Any, target_mv: str, req_mv: str | None) -> tuple[str | None, float]:
    with store.get_sqlite_session() as s:
        mv = resolve_model_version(s, target_mv) if target_mv else None
        if mv is None and not req_mv:
            mv = resolve_model_version(s, None, fallback_active=True)
        if mv is not None:
            return mv.version, float(mv.threshold_weight)
    return None, 0.0


def _resolve_export_clusters_table(con: Any, raw_mv: str | None) -> str | None:
    if raw_mv:
        cands = [f"clusters_{v}" for v in version_variants(raw_mv)]
        return next((t for t in cands if su.SAFE_IDENTIFIER_REGEX.match(t) and su.table_exists(con, t)), None)
    return su.resolve_active_clusters_table(con)


def _create_weighted_clusters_export_view(con: Any, store: Any, tbl: str, raw_mv: str | None) -> str | None:
    cl_cols = su.describe_cols(con, tbl)
    if {"min_weight", "max_weight", "mean_weight"} <= {c.lower() for c in cl_cols}:
        return None
    cfg = store.read_config() if store is not None else {}
    req_mv = raw_mv.strip() or None if isinstance(raw_mv, str) else None
    target_mv = req_mv or str(cfg.get("active_model_version") or "").strip()
    found_ver, threshold = (
        _lookup_export_model_threshold(store, target_mv, req_mv) if store is not None else (None, 0.0)
    )
    scored_src = find_scored_source_for_con(con, store, found_ver or req_mv, fallback_any=req_mv is None)
    q_tbl = su.escape_identifier(tbl)
    c_uid_col = resolve_clusters_uid_col(con, tbl, cfg)
    use_comp = is_multisource_clusters(con, tbl, cfg, scored_src=scored_src)
    src_canon_map = _configured_source_canon_map(cfg) if use_comp else None
    sp_info = scored_pair_info(
        con,
        use_comp,
        scored_src=scored_src,
        preferred_uid=su.preferred_uid_from_cfg(cfg) or c_uid_col,
        source_canon_map=src_canon_map,
    )
    proj_cols = ", ".join(f"c.{su.escape_identifier(c)}" for c in cl_cols)
    view_name = f"_fused_exp_clusters_{uuid.uuid4().hex[:8]}"
    q_view = su.escape_identifier(view_name)
    if sp_info is None:
        con.execute(
            f"CREATE OR REPLACE VIEW {q_view} AS SELECT {proj_cols}, NULL::DOUBLE AS min_weight, NULL::DOUBLE AS max_weight, NULL::DOUBLE AS mean_weight FROM {q_tbl} c"  # noqa: S608
        )
        return view_name
    m_uid = _clusters_uid_sql(
        {c.lower() for c in cl_cols},
        alias="c",
        is_ms=use_comp,
        source_canon_map=src_canon_map,
        lower_pfx=True,
        uid_col=c_uid_col,
    )
    sizes_cte = f"cluster_sizes AS (SELECT CAST(cluster_id AS VARCHAR) AS cluster_id, COUNT(*)::INT AS size FROM {q_tbl} GROUP BY cluster_id)"  # noqa: S608
    members_cte = f"members AS (SELECT CAST(c.cluster_id AS VARCHAR) AS cluster_id, {m_uid} AS uid FROM {q_tbl} c JOIN cluster_sizes cs ON CAST(c.cluster_id AS VARCHAR) = cs.cluster_id WHERE cs.size > 1)"  # noqa: S608
    thresh_val = float(threshold)
    if not math.isfinite(thresh_val):
        raise ValueError(f"Export cluster weight threshold must be finite, got {threshold!r}.")
    weights_cte = intra_cluster_weights_cte_sql(sp_info, repr(thresh_val))
    con.execute(
        f"CREATE OR REPLACE VIEW {q_view} AS WITH {sizes_cte}, {members_cte}, {weights_cte} "  # noqa: S608
        f"SELECT {proj_cols}, ec.min_weight, ec.max_weight, ec.mean_weight FROM {q_tbl} c LEFT JOIN edge_counts ec ON CAST(c.cluster_id AS VARCHAR) = ec.cluster_id"
    )
    return view_name


def _check_excel_cluster_row_limit(con: Any, tbl: str, orig_params: Mapping[str, Any]) -> bool:
    fmt = str(orig_params.get("format") or "parquet").lower()
    exp_type = str(orig_params.get("export_type") or "").lower()
    if fmt not in ("excel", "xlsx") and exp_type != "excel":
        return False
    where = orig_params.get("where_clause")
    if where:
        su.validate_where_clause(str(where))
    w_sql = f" WHERE {where}" if where else ""
    cnt_row = con.execute(f"SELECT COUNT(*) FROM {su.escape_identifier(tbl)}{w_sql}").fetchone()  # noqa: S608
    max_excel_rows = int(_exp_attr("EXCEL_MAX_DATA_ROWS", EXCEL_MAX_DATA_ROWS))
    if (n := int((cnt_row or [0])[0] or 0)) > max_excel_rows:
        raise ValueError(f"EXCEL_ROW_LIMIT_EXCEEDED: {n:,} > {max_excel_rows:,}")
    return True


def _where_uses_weight_cols(where: Any) -> bool:
    if not where:
        return False
    low = str(where).lower()
    return any(col in low for col in _WEIGHT_COLS)


def _prepare_clusters_export_view(
    con: Any, store: Any, orig_params: Mapping[str, Any], raw_mv: str | None
) -> tuple[str | None, bool]:
    tbl = _resolve_export_clusters_table(con, raw_mv)
    if tbl is None:
        return None, False
    needs_weight_where = _where_uses_weight_cols(orig_params.get("where_clause"))
    excel_checked = False
    if not needs_weight_where:
        excel_checked = _check_excel_cluster_row_limit(con, tbl, orig_params)
    view_name = _create_weighted_clusters_export_view(con, store, tbl, raw_mv)
    if needs_weight_where:
        excel_checked = _check_excel_cluster_row_limit(con, view_name or tbl, orig_params)
    return view_name, excel_checked


def execute_clusters_export_job(ctx: JobContext) -> Path:
    view_name: str | None = None
    orig_params = dict(ctx.params or {})
    if orig_params.get("export_type") in ("golden_records", "posterior_mi"):
        return run_export_job(ctx)
    raw_mv = str(orig_params["model_version"]) if orig_params.get("model_version") else None
    excel_checked = False
    try:
        con = ctx.get_duckdb_cursor()
        try:
            view_name, excel_checked = _prepare_clusters_export_view(con, ctx.store, orig_params, raw_mv)
        finally:
            with suppress(Exception):
                con.close()
        if view_name is not None or excel_checked:
            ctx.params = {
                **orig_params,
                **({"table_name": view_name} if view_name is not None else {}),
                **({"_excel_count_checked": True} if excel_checked else {}),
            }
        return run_export_job(ctx)
    finally:
        ctx.params = orig_params
        if view_name is not None:
            dcon = ctx.store.get_duckdb_cursor()
            try:
                su.drop_rel(dcon, view_name)
            finally:
                with suppress(Exception):
                    dcon.close()
