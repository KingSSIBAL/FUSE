"""Benchmark, holdout, and clerical error pair queries for Dashboard."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from fused_engine.api.deps import find_scored_source, mount_scored_table
from fused_engine.cluster.runner import clean_truth_expr, resolve_all_truth_tables, verify_truth_cluster_cardinality
from fused_engine.sqlutil import (
    canonical_source_name,
    describe_cols,
    escape_identifier,
    normalize_link_mode,
    preferred_uid_from_cfg,
    resolve_input_tables,
    resolve_link_type,
    resolve_pair_id_col,
)

if TYPE_CHECKING:
    from fused_engine.api.routers.dashboard_holdout_context import HoldoutEvalContext
    from fused_engine.schemas import BenchmarkErrorPair
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

from fused_engine.api.routers.dashboard_holdout_eval import (
    _canon_error_pair,
    _extract_error_rows_from_scored,
    _format_holdout_error_pairs,
    compute_holdout_evaluation,
    score_clerical_labels_unfloored,
    sqlite_labels_predictions_sql,
)


def cfg_truth_link_type(con: Any, cfg: Mapping[str, Any] | None, *, fallback_tables: int = 0) -> str | None:
    if not cfg or not cfg.get("link_mode"):
        return None
    n_tbls = len(resolve_input_tables(con, dict(cfg))) or len(cfg.get("sources") or ()) or fallback_tables or 2
    return resolve_link_type(dict(cfg), max(1, n_tbls))


def _scored_needs_source_join(con: Any, scored_table: str, truth_srcs: Sequence[str]) -> bool:
    q_sp = escape_identifier(scored_table)
    sl_c = "NULLIF(regexp_replace(LOWER(TRIM(CAST(source_dataset_l AS VARCHAR))), '^(norm_|src_)', ''), '')"
    sr_c = "NULLIF(regexp_replace(LOWER(TRIM(CAST(source_dataset_r AS VARCHAR))), '^(norm_|src_)', ''), '')"
    t_list = sorted({s for s in truth_srcs if s})
    if t_list:
        cond = (
            f"({sl_c} IS NOT NULL AND {sr_c} IS NOT NULL AND {sl_c} != {sr_c}) "
            f"OR ({sl_c} IS NOT NULL AND {sl_c} != 'default' AND NOT ({sl_c} IN (SELECT UNNEST(?::VARCHAR[])))) "
            f"OR ({sr_c} IS NOT NULL AND {sr_c} != 'default' AND NOT ({sr_c} IN (SELECT UNNEST(?::VARCHAR[]))))"
        )
        return con.execute(f"SELECT 1 FROM {q_sp} WHERE {cond} LIMIT 1", [t_list, t_list]).fetchone() is not None  # noqa: S608
    return (
        con.execute(
            f"SELECT 1 FROM {q_sp} WHERE {sl_c} IS NOT NULL AND {sr_c} IS NOT NULL AND {sl_c} != {sr_c} LIMIT 1"  # noqa: S608
        ).fetchone()
        is not None
    )


def _truth_table_src_info(
    con: Any,
    tbl: str,
    u_col: str,
    t_col: str,
    *,
    link_type: str | None = None,
    verify_fn: Callable[..., Any] = verify_truth_cluster_cardinality,
) -> tuple[str, str, str, list[str], bool]:
    verify_fn(con, tbl, truth_col=t_col, link_type=link_type)
    t_cols = {c.lower(): c for c in describe_cols(con, tbl)}
    src_lit = tbl.replace("'", "''")
    tbl_src_sql = f"regexp_replace(LOWER('{src_lit}'), '^(src_|norm_)', '')"
    if "source_dataset" not in t_cols:
        return tbl_src_sql, u_col, t_col, [canonical_source_name(tbl, lower=True)], False
    q_sd = escape_identifier(t_cols["source_dataset"])
    sd_clean = f"NULLIF(regexp_replace(LOWER(TRIM(CAST({q_sd} AS VARCHAR))), '^(src_|norm_)', ''), '')"
    src_expr = f"COALESCE({sd_clean}, {tbl_src_sql})"
    distinct_srcs = [
        str(r[0])
        for r in con.execute(f"SELECT DISTINCT {src_expr} FROM {escape_identifier(tbl)}").fetchall()  # noqa: S608
        if r[0]
    ]
    return src_expr, u_col, t_col, (distinct_srcs or [canonical_source_name(tbl, lower=True)]), len(distinct_srcs) > 1


def _is_dedupe_only_cfg(cfg: Mapping[str, Any] | None, cfg_srcs_len: int) -> bool:
    if not cfg:
        return False
    if normalize_link_mode(cfg.get("link_mode"), default="") in ("dedupe", "dedupe_only"):
        return True
    return cfg_srcs_len > 1 and resolve_link_type(dict(cfg), cfg_srcs_len) == "dedupe_only"


def _build_benchmark_errors_sql(
    con: Any,
    tbl_list: list[tuple[str, str, str]],
    scored_table: str,
    cfg: Mapping[str, Any] | None,
    *,
    verify_fn: Callable[..., Any] = verify_truth_cluster_cardinality,
) -> str:
    sp_col_list = describe_cols(con, scored_table)
    has_sources = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c in sp_col_list}
    cfg_srcs = [s for s in ((cfg or {}).get("sources") or ()) if isinstance(s, Mapping)] if cfg else []
    eff_lt = cfg_truth_link_type(con, cfg, fallback_tables=len(tbl_list))
    infos = [
        _truth_table_src_info(con, tbl, u_col, t_col, link_type=eff_lt, verify_fn=verify_fn)
        for tbl, u_col, t_col in tbl_list
    ]
    truth_srcs = [s for _, _, _, srcs, _ in infos for s in srcs]
    is_multi = len(tbl_list) > 1 or len(cfg_srcs) > 1 or any(ms for *_, ms in infos)
    scope_dedupe = is_multi and _is_dedupe_only_cfg(cfg, len(cfg_srcs))
    use_src_join = has_sources and (is_multi or _scored_needs_source_join(con, scored_table, truth_srcs))
    u_set = {u for _, u, _ in tbl_list}
    pref_uid = next(iter(u_set)) if len(u_set) == 1 else None
    q_uid_l = f"s.{escape_identifier(resolve_pair_id_col(sp_col_list, 'l', preferred_uid=pref_uid, default='unique_id_l') or 'unique_id_l')}"
    q_uid_r = f"s.{escape_identifier(resolve_pair_id_col(sp_col_list, 'r', preferred_uid=pref_uid, default='unique_id_r') or 'unique_id_r')}"
    union_parts: list[str] = []
    for (tbl, _, _), (src_expr, u_col, t_col, _, _) in zip(tbl_list, infos, strict=True):
        clean_c = clean_truth_expr(escape_identifier(t_col))
        cid_sql = (
            f"CASE WHEN ({clean_c}) IS NULL THEN NULL ELSE ({src_expr}) || '::' || ({clean_c}) END"
            if scope_dedupe
            else clean_c
        )
        union_parts.append(
            f"SELECT {src_expr} AS src_key, CAST({escape_identifier(u_col)} AS VARCHAR) AS uid, {cid_sql} AS raw_cid FROM {escape_identifier(tbl)} WHERE {escape_identifier(u_col)} IS NOT NULL"  # noqa: S608
        )
    part_cols = "src_key, uid" if use_src_join else "uid"
    join_l = (
        f"CAST({q_uid_l} AS VARCHAR) = tl.uid AND regexp_replace(LOWER(CAST(s.source_dataset_l AS VARCHAR)), '^(src_|norm_)', '') = tl.src_key"
        if use_src_join
        else f"CAST({q_uid_l} AS VARCHAR) = tl.uid"
    )
    join_r = (
        f"CAST({q_uid_r} AS VARCHAR) = tr.uid AND regexp_replace(LOWER(CAST(s.source_dataset_r AS VARCHAR)), '^(src_|norm_)', '') = tr.src_key"
        if use_src_join
        else f"CAST({q_uid_r} AS VARCHAR) = tr.uid"
    )
    not_self = "NOT (tl.src_key = tr.src_key AND tl.uid = tr.uid)" if use_src_join else "tl.uid != tr.uid"
    src_cols = "CAST(s.source_dataset_l AS VARCHAR), CAST(s.source_dataset_r AS VARCHAR)" if has_sources else "'', ''"
    return (
        f"WITH raw_truth AS ({' UNION ALL '.join(union_parts)}), "  # noqa: S608
        f"dedup_truth AS (SELECT src_key, uid, raw_cid FROM raw_truth QUALIFY ROW_NUMBER() OVER (PARTITION BY {part_cols} ORDER BY raw_cid) = 1), "
        f"truth_nodes AS (SELECT src_key, uid, COALESCE(raw_cid, '__singleton_truth__' || src_key || ':' || uid) AS truth_cid FROM dedup_truth) "
        f"SELECT CAST({q_uid_l} AS VARCHAR), CAST({q_uid_r} AS VARCHAR), COALESCE(s.match_weight, 0.0)::DOUBLE, (tl.truth_cid = tr.truth_cid) AS is_tm, {src_cols}, COUNT(*) OVER () "
        f"FROM {escape_identifier(scored_table)} s INNER JOIN truth_nodes tl ON {join_l} INNER JOIN truth_nodes tr ON {join_r} "
        f"WHERE {not_self} AND ((s.match_weight >= ? AND tl.truth_cid != tr.truth_cid) OR (s.match_weight < ? AND tl.truth_cid = tr.truth_cid)) "
        f"ORDER BY ABS(COALESCE(s.match_weight, 0.0) - ?) ASC, CAST({q_uid_l} AS VARCHAR) ASC, CAST({q_uid_r} AS VARCHAR) ASC LIMIT 100"
    )


def query_benchmark_errors(
    con: Any,
    truth_tables: Sequence[tuple[str, str, str]] | None = None,
    threshold_w: float = 0.0,
    *,
    scored_table: str = "scored_pairs",
    cfg: Mapping[str, Any] | None = None,
    verify_fn: Callable[..., Any] = verify_truth_cluster_cardinality,
) -> tuple[list[BenchmarkErrorPair], int]:
    if not truth_tables:
        return [], 0
    sql = _build_benchmark_errors_sql(con, list(truth_tables), scored_table, cfg, verify_fn=verify_fn)
    rows = con.execute(sql, [threshold_w, threshold_w, threshold_w]).fetchall()
    error_pairs = [
        _canon_error_pair(u_l, u_r, s_l, s_r, mw, is_fn=bool(is_tm)) for u_l, u_r, mw, is_tm, s_l, s_r, _ in rows
    ]
    return error_pairs, (int(rows[0][6]) if rows else 0)


def _holdout_errors(
    con: Any,
    store: ProjectStore,
    mv: ModelVersion | None,
    cfg: Mapping[str, Any],
    holdout_ctx: HoldoutEvalContext | None,
    threshold_w: float,
    *,
    precomputed_ho_errors: tuple[list[BenchmarkErrorPair], int] | None = None,
) -> tuple[list[BenchmarkErrorPair], int]:
    if holdout_ctx is None or not holdout_ctx.rows:
        return [], 0
    if precomputed_ho_errors is not None:
        return precomputed_ho_errors
    _, _, err_pairs, err_total = compute_holdout_evaluation(
        con, store, mv, cfg, holdout_ctx, threshold_w=threshold_w, include_errors=True
    )
    return err_pairs, err_total


def _scored_rows_from_sql_source(
    con: Any, session: Any, scored_src: str | None, mv_lsid: str | None, cfg: Mapping[str, Any]
) -> list[dict[str, Any]]:
    if not scored_src:
        return []
    with sqlite_labels_predictions_sql(
        con, session, scored_src, label_set_id=mv_lsid, preferred_uid=preferred_uid_from_cfg(cfg), include_ids=True
    ) as sql:
        return con.sql(sql).to_arrow_table().to_pylist() if sql else []


def _query_clerical_label_errors(
    con: Any,
    store: ProjectStore,
    session: Any,
    mv: ModelVersion | None,
    mv_ver: str | None,
    threshold_w: float,
    cfg: Mapping[str, Any],
) -> tuple[list[BenchmarkErrorPair], int]:
    mv_lsid = mv.label_set_id if mv else None
    scored_rows = score_clerical_labels_unfloored(con, store, session, mv, cfg, mv_lsid)
    if scored_rows is None:
        scored_src = find_scored_source(
            store, mv_ver, fallback_any=mv_ver is None, include_pool=False
        ) or find_scored_source(store, mv_ver, fallback_any=mv_ver is None, include_pool=True)
        scored_rows = _scored_rows_from_sql_source(con, session, scored_src, mv_lsid, cfg)
    err_rows = _extract_error_rows_from_scored(scored_rows, threshold_w)
    return _format_holdout_error_pairs(err_rows, threshold_w) if err_rows else ([], 0)


def collect_dashboard_errors(
    con: Any,
    store: ProjectStore,
    session: Any,
    mv: ModelVersion | None,
    mv_ver: str | None,
    threshold_w: float,
    mode: str,
    holdout_ctx: HoldoutEvalContext | None,
    *,
    cfg: Mapping[str, Any] | None = None,
    precomputed_ho_errors: tuple[list[BenchmarkErrorPair], int] | None = None,
    verify_fn: Callable[..., Any] = verify_truth_cluster_cardinality,
) -> tuple[list[BenchmarkErrorPair], int]:
    eff_cfg = cfg if cfg is not None else store.read_config()
    if mode == "holdout":
        return _holdout_errors(
            con, store, mv, eff_cfg, holdout_ctx, threshold_w, precomputed_ho_errors=precomputed_ho_errors
        )
    if mode != "training":
        with mount_scored_table(con, store, mv_ver) as (scored_tbl, _):
            if scored_tbl and (truth_tables := resolve_all_truth_tables(con, store, cfg=eff_cfg)):
                return query_benchmark_errors(
                    con,
                    truth_tables=truth_tables,
                    threshold_w=threshold_w,
                    scored_table=scored_tbl,
                    cfg=eff_cfg,
                    verify_fn=verify_fn,
                )
    if mode == "auto" and holdout_ctx is not None and holdout_ctx.rows:
        return _holdout_errors(
            con, store, mv, eff_cfg, holdout_ctx, threshold_w, precomputed_ho_errors=precomputed_ho_errors
        )
    return _query_clerical_label_errors(con, store, session, mv, mv_ver, threshold_w, eff_cfg)
