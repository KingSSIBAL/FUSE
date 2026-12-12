"""Blocking suggestion estimation and meta-blocking preview helpers."""

from __future__ import annotations

import sys
import uuid
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status

from fused_engine.api.deps import parse_blocking_rules
from fused_engine.blocking import (
    BlockKeySpec,
    MetaBlockingLinkType,
    compute_total_possible_pairs,
    count_comparisons_with_records,
    has_array_explode_rules,
    prune_candidate_pairs_metablocking,
    split_metablocking_rule_keys,
)
from fused_engine.schemas import BlockingRule
from fused_engine.schemas.matching_models import MetablockingPreviewRequest, MetablockingPreviewResponse
from fused_engine.sqlutil import (
    TRUTH_COL_CANDIDATES,
    canonical_link_type,
    count_table_rows,
    derive_table_sample_seed,
    describe_cols,
    drop_rel,
    escape_identifier,
    resolve_link_type,
    resolve_project_seed,
    resolve_unique_id_col,
    sql_str,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fused_engine.api.deps import DuckCon


def _pkg_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("fused_engine.api.routers.blocking")
    return getattr(pkg, name, default) if pkg is not None else default


def _sug_part(t: str, cm: dict[str, str], key_cols: list[str], smp: str, *, with_cnt: bool) -> str:
    raw_cols = [escape_identifier(cm[c.lower()]) for c in key_cols]
    sel = ", ".join(f"{qc} AS {escape_identifier(c)}" for qc, c in zip(raw_cols, key_cols, strict=True))
    nn = " AND ".join(f"{qc} IS NOT NULL" for qc in raw_cols)
    if not with_cnt:
        return f"SELECT {sel} FROM {escape_identifier(t)} WHERE {nn}{smp}"  # noqa: S608
    raw_list = ", ".join(raw_cols)
    src = (
        f"(SELECT {raw_list} FROM {escape_identifier(t)} WHERE {nn}{smp})"  # noqa: S608
        if smp
        else f"{escape_identifier(t)} WHERE {nn}"
    )
    return f"SELECT {sel}, COUNT(*)::BIGINT AS cnt FROM {src} GROUP BY {raw_list}"  # noqa: S608


def _suggestion_sql(
    tbls: list[str], key_cols: list[str], link_type: str, col_maps: list[dict[str, str]], *, sampled: bool, seed: int
) -> str:
    key_exprs = ", ".join(escape_identifier(c) for c in key_cols)

    def _smp(idx: int) -> str:
        return (
            f" USING SAMPLE bernoulli(5 PERCENT) REPEATABLE ({derive_table_sample_seed(seed, idx)})" if sampled else ""
        )

    lt = canonical_link_type(link_type)
    if lt == "link_only" and len(tbls) < 2:
        return "SELECT 0::BIGINT"
    if lt == "dedupe_only" or len(tbls) == 1:
        tcols = [escape_identifier(col_maps[0][c.lower()]) for c in key_cols]
        nn = " AND ".join(f"{qc} IS NOT NULL" for qc in tcols)
        tcol_list = ", ".join(tcols)
        smp0 = _smp(0)
        src = (
            f"(SELECT {tcol_list} FROM {escape_identifier(tbls[0])} WHERE {nn}{smp0})"  # noqa: S608
            if smp0
            else f"{escape_identifier(tbls[0])} WHERE {nn}"
        )
        return f"SELECT COALESCE(SUM(cnt * (cnt - 1) / 2), 0)::BIGINT FROM (SELECT COUNT(*)::BIGINT AS cnt FROM {src} GROUP BY {tcol_list})"  # noqa: S608
    if lt == "link_only":
        parts = [
            _sug_part(t, cm, key_cols, _smp(idx), with_cnt=True)
            for idx, (t, cm) in enumerate(zip(tbls, col_maps, strict=True))
        ]
        return f"WITH grp AS ({' UNION ALL '.join(parts)}), tot AS (SELECT SUM(cnt)::BIGINT AS tc, SUM(cnt * cnt)::BIGINT AS sq FROM grp GROUP BY {key_exprs}) SELECT COALESCE(SUM((tc * tc - sq) / 2), 0)::BIGINT FROM tot"  # noqa: S608
    parts = [
        _sug_part(t, cm, key_cols, _smp(idx), with_cnt=False)
        for idx, (t, cm) in enumerate(zip(tbls, col_maps, strict=True))
    ]
    return f"SELECT COALESCE(SUM(cnt * (cnt - 1) / 2), 0)::BIGINT FROM (SELECT COUNT(*)::BIGINT AS cnt FROM ({' UNION ALL '.join(parts)}) GROUP BY {key_exprs})"  # noqa: S608


def estimate_suggestion_pairs(
    con: DuckCon,
    tbls: list[str],
    key_cols: list[str],
    link_type: str,
    col_maps: list[dict[str, str]],
    *,
    seed: int = 42,
    store: Any = None,
) -> int:
    lt = canonical_link_type(link_type)
    if lt == "link_only" and len(tbls) < 2:
        return 0
    count_rows_fn = _pkg_attr("count_table_rows", count_table_rows)
    total_pairs_fn = _pkg_attr("compute_total_possible_pairs", compute_total_possible_pairs)
    sampled = any(count_rows_fn(con, t, store) > 1_000_000 for t in tbls)
    row = con.execute(_suggestion_sql(tbls, key_cols, lt, col_maps, sampled=sampled, seed=int(seed))).fetchone()
    raw_est = (max(0, int(row[0])) * (400 if sampled else 1)) if row and row[0] is not None else 0
    return int(min(raw_est, total_pairs_fn(con, tbls, link_type=lt, store=store))) if sampled else raw_est


def _excluded_suggestion_cols(cfg: dict[str, Any]) -> set[str]:
    excluded = {"__row", "unique_id", "source_dataset", *(c.lower() for c in TRUTH_COL_CANDIDATES)}
    if cfg.get("truth_col"):
        excluded.add(str(cfg["truth_col"]).lower())
    for s in cfg.get("sources", []):
        if isinstance(s, dict):
            for k in ("unique_id_col", "truth_col"):
                if s.get(k):
                    excluded.add(str(s[k]).lower())
    return excluded


def _mb_preview_select(con: DuckCon, alias: str, tbl: str, uid_col: str) -> str:
    cols = describe_cols(con, tbl)
    col_low = {c.lower(): c for c in cols}
    actual_uid = col_low.get(uid_col.lower(), uid_col)
    uid_expr = (
        f'CAST({escape_identifier(actual_uid)} AS VARCHAR) AS "__fuse_mb_uid"'
        if actual_uid.lower() in col_low
        else 'NULL::VARCHAR AS "__fuse_mb_uid"'
    )
    attr_cols = [c for c in cols if c.lower() not in ("source_dataset", "__fuse_mb_uid")]
    proj = ", ".join(escape_identifier(c) for c in attr_cols)
    sel = f"{sql_str(alias)} AS source_dataset, {uid_expr}" + (f", {proj}" if proj else "")
    return f"SELECT {sel} FROM {escape_identifier(tbl)}"  # noqa: S608


def _prepare_mb_preview_table(
    con: DuckCon, input_tables: dict[str, str], cfg: dict[str, Any], *, link_type: str = "link_and_dedupe"
) -> tuple[str, str, str | None, str | None]:
    first_src, first_tbl = next(iter(input_tables.items()))
    uid_col = resolve_unique_id_col(con, first_tbl, cfg=cfg, source_name=first_src)
    if len(input_tables) == 1 or canonical_link_type(link_type) == "dedupe_only":
        return first_tbl, uid_col, None, None
    vn = f"_fuse_mb_prev_{uuid.uuid4().hex[:8]}"
    parts = [
        _mb_preview_select(con, alias, tbl, resolve_unique_id_col(con, tbl, cfg=cfg, source_name=alias))
        for alias, tbl in input_tables.items()
    ]
    con.execute(f"CREATE OR REPLACE TEMP VIEW {escape_identifier(vn)} AS {' UNION ALL BY NAME '.join(parts)}")
    return vn, "__fuse_mb_uid", "source_dataset", vn


def _resolve_mb_preview_inputs(
    con: DuckCon, in_tbl: str, req: MetablockingPreviewRequest, rules: list[BlockingRule], cfg: dict[str, Any]
) -> tuple[Sequence[BlockKeySpec], list[str]]:
    avail = {c.lower(): c for c in describe_cols(con, in_tbl) if c}
    if req.block_columns:
        cleaned = [c.strip() for c in req.block_columns if c.strip()]
        if missing := [c for c in cleaned if c.lower() not in avail]:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unknown block_columns for meta-blocking preview: {missing}",
            )
        return [avail[c.lower()] for c in cleaned], []
    block_cols, exact_rules = split_metablocking_rule_keys(con, in_tbl, rules)
    if block_cols or exact_rules:
        return block_cols, exact_rules
    excluded = _excluded_suggestion_cols(cfg)
    return [c for c in avail.values() if not c.startswith("__") and c.lower() not in excluded][:2], []


def _mb_link_type(link_type: str, has_src: bool) -> MetaBlockingLinkType:
    if not has_src:
        return "dedupe_only"
    lt = canonical_link_type(link_type)
    return "link_only" if lt == "link_only" else ("link_and_dedupe" if lt == "link_and_dedupe" else "dedupe_only")


def _compute_mb_preview(
    con: DuckCon,
    cfg: dict[str, Any],
    input_tables: dict[str, str],
    req: MetablockingPreviewRequest,
    *,
    validate_rules: Callable[[list[BlockingRule]], list[BlockingRule]],
) -> MetablockingPreviewResponse:
    rules = req.rules if req.rules is not None else parse_blocking_rules(cfg)
    enabled_rules = [r for r in rules if r.enabled]
    link_type = resolve_link_type(cfg, len(input_tables))
    temp_view: str | None = None
    mb_tbl: str | None = None
    try:
        in_tbl, uid_col, src_col, temp_view = _prepare_mb_preview_table(con, input_tables, cfg, link_type=link_type)
        block_cols, exact_rules = _resolve_mb_preview_inputs(con, in_tbl, req, enabled_rules, cfg)
        if not block_cols and not exact_rules:
            return MetablockingPreviewResponse(
                edge_reduction_pct=0.0,
                raw_pairs=0,
                kept_pairs=0,
                method=req.method,
                k=req.k,
                max_block_size=req.max_block_size,
            )
        use_explicit_cols = bool(req.block_columns)
        count_rules = (
            [
                BlockingRule(id=f"mb_{i}", rule_sql=f"l.{escape_identifier(c)} = r.{escape_identifier(c)}")
                for i, c in enumerate(block_cols)
                if isinstance(c, str)
            ]
            if (use_explicit_cols or not enabled_rules)
            else validate_rules(enabled_rules)
        )
        cnt_res, _, _, _ = count_comparisons_with_records(
            con=con,
            input_tables=input_tables,
            rules=count_rules,
            link_type=link_type,
            record_sample_proportion=1.0,
            seed=resolve_project_seed(cfg),
            store=None,
        )
        raw_pairs = cnt_res[-1].cumulative_pair_count if cnt_res else 0
        if not req.enabled or (not use_explicit_cols and has_array_explode_rules(enabled_rules)):
            return MetablockingPreviewResponse(
                edge_reduction_pct=0.0,
                raw_pairs=raw_pairs,
                kept_pairs=raw_pairs,
                method=req.method,
                k=req.k,
                max_block_size=req.max_block_size,
            )
        mb_res = prune_candidate_pairs_metablocking(
            con,
            in_tbl,
            block_cols,
            unique_id_col=uid_col,
            source_dataset_col=src_col,
            link_type=_mb_link_type(link_type, src_col is not None),
            mode=req.method,
            k=req.k,
            max_block_size=req.max_block_size,
            exact_key_rules=exact_rules or None,
        )
        mb_tbl = mb_res.output_table
        eff_raw = max(raw_pairs, mb_res.pair_count)
        reduction = round(max(0.0, min(100.0, (1.0 - mb_res.pair_count / eff_raw) * 100.0)), 2) if eff_raw > 0 else 0.0
        return MetablockingPreviewResponse(
            edge_reduction_pct=reduction,
            raw_pairs=eff_raw,
            kept_pairs=mb_res.pair_count,
            method=req.method,
            k=req.k,
            max_block_size=req.max_block_size,
        )
    finally:
        if mb_tbl is not None:
            drop_rel(con, mb_tbl)
        if temp_view is not None:
            drop_rel(con, temp_view)
