"""Blocking router: blocking rules configuration, validation, suggestions, and pair analysis."""

from __future__ import annotations

import contextlib
import logging
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from fused_engine.api.deps import get_current_store, parse_blocking_rules, prob, save_config_models, verify_token
from fused_engine.blocking import (
    ComparisonCountResult,
    MetaBlockingLinkType,
    blocking_cache_prefix,
    blocking_rule_cache_key,
    build_blocking_chart_spec_from_counts,
    compute_total_possible_pairs,
    count_comparisons_with_records,
    count_or_rule_union,
    detect_block_skew,
    filter_branch_arrays,
    has_array_explode_rules,
    prune_candidate_pairs_metablocking,
    split_metablocking_rules,
    upsert_blocking_cache,
    validate_arrays_to_explode,
    validate_blocking_sql,
)
from fused_engine.errors import FuseProblemError
from fused_engine.schemas import (
    BlockingAnalysisRequest,
    BlockingRule,
    BlockingSuggestion,
    BlockingValidateRequest,
    BlockingValidateResponse,
    MetablockingConfig,
)
from fused_engine.schemas.matching_models import (
    BlockingAnalyseResponse,
    BlockingRuleAnalysisResult,
    MetablockingPreviewRequest,
    MetablockingPreviewResponse,
)
from fused_engine.sqlutil import (
    TRUTH_COL_CANDIDATES,
    count_table_rows,
    derive_table_sample_seed,
    describe_cols,
    drop_rel,
    escape_identifier,
    project_select_sql,
    resolve_input_tables,
    resolve_link_type,
    resolve_project_seed,
    resolve_unique_id_col,
    split_top_level_or_rules,
    sql_str,
)
from fused_engine.storage.models import BlockingCache
from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/blocking", tags=["Blocking"], dependencies=[Depends(verify_token)])


def validate_rules_or_400(rules: list[BlockingRule]) -> list[BlockingRule]:
    validated: list[BlockingRule] = []
    for r in rules:
        try:
            if not (branches := split_top_level_or_rules(r.rule_sql)):
                raise ValueError("Blocking rule SQL cannot be empty.")
            multi = len(branches) > 1
            for idx, branch in enumerate(branches, start=1):
                norm_sql = validate_blocking_sql(branch)
                cleaned_arr = validate_arrays_to_explode(r.arrays_to_explode)
                branch_arr = (
                    filter_branch_arrays(norm_sql, cleaned_arr) if (multi and cleaned_arr is not None) else cleaned_arr
                )
                validated.append(
                    BlockingRule(
                        id=f"{r.id}_{idx}" if multi else r.id,
                        rule_sql=norm_sql,
                        description=r.description,
                        enabled=r.enabled,
                        arrays_to_explode=branch_arr,
                    )
                )
        except ValueError as e:
            code = "BLOCKING_NO_EQUI_JOIN" if "BLOCKING_NO_EQUI_JOIN" in str(e) else "INVALID_BLOCKING_RULE"
            raise prob(
                status.HTTP_400_BAD_REQUEST,
                code,
                f"Invalid blocking rule '{r.id}': {e}",
                "Ensure blocking rules contain an equi-join anchor (l.col = r.col) and valid SQL syntax.",
            ) from e
    return validated


@router.post("/validate", response_model=BlockingValidateResponse)
def validate_blocking_rule_endpoint(req: BlockingValidateRequest) -> BlockingValidateResponse:
    if not (raw := req.rule_sql.strip()):
        return BlockingValidateResponse(
            valid=False, normalized_rules=[], error="Blocking rule SQL cannot be empty.", code="EMPTY_BLOCKING_RULE"
        )
    try:
        return BlockingValidateResponse(
            valid=True, normalized_rules=[validate_blocking_sql(b) for b in split_top_level_or_rules(raw)]
        )
    except ValueError as e:
        return BlockingValidateResponse(
            valid=False,
            normalized_rules=[],
            error=str(e),
            code="BLOCKING_NO_EQUI_JOIN" if "BLOCKING_NO_EQUI_JOIN" in str(e) else "INVALID_BLOCKING_RULE",
        )


@router.get("/rules", response_model=list[BlockingRule])
def list_blocking_rules(store: ProjectStore = Depends(get_current_store)) -> list[BlockingRule]:
    return parse_blocking_rules(store.read_config())


@router.put("/rules", response_model=list[BlockingRule])
def save_blocking_rules(
    rules: list[BlockingRule], store: ProjectStore = Depends(get_current_store)
) -> list[BlockingRule]:
    validated = validate_rules_or_400(rules)
    save_config_models(store, "blocking", validated)
    with contextlib.suppress(Exception):
        store.mark_stage_done(
            "blocking", invalidate_downstream=True, reason="Blocking rules modified"
        ) if validated else store.invalidate_downstream_stages("blocking", reason="Blocking rules modified")
    return validated


_SKEW_SAMPLE_LIMIT = 500_000


def skew_cache_key(rule: BlockingRule, prefix: str) -> str:
    return blocking_rule_cache_key(prefix, rule.rule_sql, rule.arrays_to_explode)[0]


def _read_skew_cache(store: ProjectStore, hashes: list[str], total_rows: int) -> dict[str, float]:
    cached: dict[str, float] = {}
    with contextlib.suppress(Exception), store.get_sqlite_session() as session:
        for h in hashes:
            if (row := session.get(BlockingCache, h)) is not None and row.largest_block_json is not None:
                lb = row.largest_block_json
                if isinstance(lb, dict) and "skew_estimate" in lb:
                    cached[h] = float(lb["skew_estimate"])
                elif isinstance(lb, list):
                    cached[h] = round(min(1.0, float(lb[0]["block_size"]) / total_rows), 4) if lb else 0.0
    return cached


def _prepare_skew_tables(
    con: Any, input_tables: dict[str, str], targets: list[str], total_rows: int, seed: int, store: ProjectStore
) -> tuple[dict[str, str], int, list[str]]:
    if total_rows <= _SKEW_SAMPLE_LIMIT:
        return input_tables, max(1, total_rows), []
    tok, skew_tables, temp_names, sample_rows = uuid.uuid4().hex[:8], dict[str, str](), list[str](), 0
    target_set = set(targets)
    for idx, (k, t) in enumerate(input_tables.items()):
        if t not in target_set:
            skew_tables[k] = t
            continue
        t_rows = count_table_rows(con, t, store)
        ns = max(1, round(_SKEW_SAMPLE_LIMIT * t_rows / total_rows))
        if t_rows > ns:
            tmp = f"_fuse_skew_{idx}_{tok}"
            t_seed = derive_table_sample_seed(seed, idx)
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE {escape_identifier(tmp)} AS {project_select_sql(con, t)} USING SAMPLE reservoir({ns} ROWS) REPEATABLE ({t_seed})"
            )
            temp_names.append(tmp)
            skew_tables[k] = tmp
            sample_rows += ns
        else:
            skew_tables[k] = t
            sample_rows += t_rows
    return skew_tables, max(1, sample_rows), temp_names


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

    if link_type == "dedupe_only" or len(tbls) == 1:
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
    if link_type == "link_only":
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
    con: Any,
    tbls: list[str],
    key_cols: list[str],
    link_type: str,
    col_maps: list[dict[str, str]],
    *,
    seed: int = 42,
    store: Any = None,
) -> int:
    sampled = any(count_table_rows(con, t, store) > 1_000_000 for t in tbls)
    row = con.execute(_suggestion_sql(tbls, key_cols, link_type, col_maps, sampled=sampled, seed=int(seed))).fetchone()
    raw_est = (max(0, int(row[0])) * (400 if sampled else 1)) if row and row[0] is not None else 0
    return (
        min(raw_est, compute_total_possible_pairs(con, tbls, link_type=link_type, store=store)) if sampled else raw_est
    )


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


@router.get("/suggestions", response_model=list[BlockingSuggestion])
def get_blocking_suggestions(store: ProjectStore = Depends(get_current_store)) -> list[BlockingSuggestion]:
    try:
        cfg = store.read_config()
        with contextlib.closing(store.get_duckdb_cursor()) as con:
            if not (input_tables := resolve_input_tables(con, cfg)):
                return []
            excluded = _excluded_suggestion_cols(cfg)
            tbls = list(input_tables.values())
            tbl_cols = [describe_cols(con, t) for t in tbls]
            col_maps = [{c.lower(): c for c in tcols} for tcols in tbl_cols]
            common = set.intersection(*(set(cm) for cm in col_maps[1:])) if len(tbls) > 1 else None
            cols = [
                c
                for c in tbl_cols[0]
                if not c.startswith("__") and c.lower() not in excluded and (common is None or c.lower() in common)
            ]
            link_type = resolve_link_type(cfg, len(tbls))
            seed = resolve_project_seed(cfg)
            suggestions: list[BlockingSuggestion] = []
            if len(cols) >= 2:
                c0, c1 = escape_identifier(cols[0]), escape_identifier(cols[1])
                est2 = estimate_suggestion_pairs(con, tbls, cols[:2], link_type, col_maps, seed=seed, store=store)
                suggestions.append(
                    BlockingSuggestion(
                        rule_sql=f"l.{c0} = r.{c0} AND l.{c1} = r.{c1}",
                        description=f"Exact match on {cols[0]} and {cols[1]}",
                        estimated_pairs=est2,
                    )
                )
            for c in cols[:2]:
                est1 = estimate_suggestion_pairs(con, tbls, [c], link_type, col_maps, seed=seed, store=store)
                suggestions.append(
                    BlockingSuggestion(
                        rule_sql=f"l.{escape_identifier(c)} = r.{escape_identifier(c)}",
                        description=f"Exact match on {c}",
                        estimated_pairs=est1,
                    )
                )
            return suggestions
    except (HTTPException, FuseProblemError):
        raise
    except Exception as exc:
        logger.warning("Failed to compute blocking suggestions: %s", exc, exc_info=True)
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "BLOCKING_SUGGESTIONS_FAILED",
            f"Failed to compute blocking rule suggestions: {exc}",
            "Verify that project source datasets and normalized views are readable in DuckDB.",
            title="Blocking Suggestions Error",
        ) from exc


def _compute_rule_skews(
    con: Any,
    store: ProjectStore,
    input_tables: dict[str, str],
    targets: list[str],
    validated_rules: list[BlockingRule],
    pfx: str,
    tot_raw: int,
    seed: int,
    link_type: str,
) -> dict[str, float]:
    total_rows = max(1, tot_raw)
    key_pairs = [blocking_rule_cache_key(pfx, rule.rule_sql, rule.arrays_to_explode) for rule in validated_rules]
    cached_skew = _read_skew_cache(
        store, [h for rule, (h, _) in zip(validated_rules, key_pairs, strict=True) if rule.enabled], total_rows
    )
    misses = [
        (rule, h, fp)
        for rule, (h, fp) in zip(validated_rules, key_pairs, strict=True)
        if rule.enabled and h not in cached_skew
    ]
    if not misses:
        return cached_skew
    to_write: list[BlockingCache] = []
    skew_tables, denom, temp_names = _prepare_skew_tables(con, input_tables, targets, tot_raw, seed, store)
    try:
        for rule, h, fp in misses:
            try:
                blocks = detect_block_skew(con=con, input_tables=skew_tables, rule=rule, limit=5, link_type=link_type)
            except Exception as exc:
                logger.warning("Block skew detection failed for rule '%s': %s", rule.id, exc)
                cached_skew[h] = 0.0
                continue
            skew = round(min(1.0, blocks[0].block_size / denom), 4) if blocks else 0.0
            block_list = [{"block_key": b.block_key, "block_size": b.block_size} for b in blocks]
            cached_skew[h] = skew
            to_write.append(
                BlockingCache(
                    rule_hash=h,
                    input_fingerprint=fp,
                    est_pairs=None,
                    largest_block_json={"skew_estimate": skew, "blocks": block_list},
                )
            )
    finally:
        for tmp in temp_names:
            drop_rel(con, tmp)
    upsert_blocking_cache(store, to_write)
    return cached_skew


def _analysis_sample_prop(total_rows: int) -> float:
    if total_rows <= 100_000:
        return 1.0
    return 0.20 if total_rows <= 1_000_000 else 0.05


def _compute_or_union_counts(
    con: Any,
    input_tables: dict[str, str],
    grouped: list[tuple[BlockingRule, list[BlockingRule]]],
    cnt_res: list[ComparisonCountResult],
    link_type: str,
    sample_prop: float,
    seed: int,
    store: ProjectStore,
) -> dict[str, int]:
    unions: dict[str, int] = {}
    first_enabled = True
    for r, branches in grouped:
        if not r.enabled:
            continue
        if len(branches) > 1:
            if (
                first_enabled
                and len(cnt_res) >= len(branches)
                and [c.rule_id for c in cnt_res[: len(branches)]] == [b.id for b in branches]
            ):
                unions[r.id] = cnt_res[len(branches) - 1].cumulative_pair_count
            else:
                unions[r.id] = count_or_rule_union(
                    con=con,
                    input_tables=input_tables,
                    branches=branches,
                    link_type=link_type,
                    record_sample_proportion=sample_prop,
                    seed=seed,
                    store=store,
                )
        first_enabled = False
    return unions


def _rule_pair_count(
    r: BlockingRule,
    branches: list[BlockingRule],
    counts_by_id: dict[tuple[str, str], int],
    counts_by_sql: dict[str, int],
    or_unions: dict[str, int],
    cap: int | None,
) -> int:
    if not r.enabled:
        return 0
    if len(branches) > 1:
        raw = or_unions.get(r.id, 0)
    else:
        b = branches[0]
        raw = counts_by_id.get((b.id, b.rule_sql), counts_by_sql.get(b.rule_sql, 0))
    return min(raw, cap) if cap is not None else raw


def _assemble_analysis_results(
    grouped: list[tuple[BlockingRule, list[BlockingRule]]],
    counts_by_id: dict[tuple[str, str], int],
    counts_by_sql: dict[str, int],
    or_unions: dict[str, int],
    cached_skew: dict[str, float],
    pfx: str,
    cap: int | None,
) -> list[BlockingRuleAnalysisResult]:
    out: list[BlockingRuleAnalysisResult] = []
    for r, branches in grouped:
        pc = _rule_pair_count(r, branches, counts_by_id, counts_by_sql, or_unions, cap)
        sk = max((cached_skew.get(skew_cache_key(b, pfx), 0.0) for b in branches), default=0.0) if r.enabled else 0.0
        out.append(BlockingRuleAnalysisResult(rule_id=r.id, pair_count=pc, cached_pairs_count=pc, skew_estimate=sk))
    return out


@router.post("/analyse", response_model=BlockingAnalyseResponse)
def analyse_blocking_rules(
    req: BlockingAnalysisRequest, store: ProjectStore = Depends(get_current_store)
) -> BlockingAnalyseResponse:
    if not req.rules:
        return BlockingAnalyseResponse(
            results=[],
            cumulative_pair_count=0,
            cached_pairs_count=0,
            total_possible_pairs=0,
            total_cartesian_pairs=0,
            chart_spec=None,
        )
    grouped = [(r, validate_rules_or_400([r])) for r in req.rules]
    validated_rules = [b for _, branches in grouped for b in branches]
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        try:
            cfg = store.read_config()
            if not (input_tables := resolve_input_tables(con, cfg)):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="No input tables configured or available for blocking analysis",
                )
            link_type = resolve_link_type(cfg, len(input_tables))
            all_tbls = list(input_tables.values())
            targets = all_tbls if link_type not in ("dedupe", "dedupe_only") and len(all_tbls) > 1 else [all_tbls[0]]
            tot_raw = sum(count_table_rows(con, t, store) for t in targets)
            seed = resolve_project_seed(cfg)
            sample_prop = _analysis_sample_prop(max(1, tot_raw))
            cnt_res, raw_recs, _, eff_prop = count_comparisons_with_records(
                con=con,
                input_tables=input_tables,
                rules=validated_rules,
                link_type=link_type,
                record_sample_proportion=sample_prop,
                seed=seed,
                store=store,
            )
            counts_by_id = {(res.rule_id, res.rule_sql): res.pair_count for res in cnt_res}
            counts_by_sql = {res.rule_sql: res.pair_count for res in cnt_res}
            or_unions = _compute_or_union_counts(
                con, input_tables, grouped, cnt_res, link_type, sample_prop, seed, store
            )
            pfx = blocking_cache_prefix(targets, link_type, sample_prop, seed, tot_raw, con=con, store=store)
            cached_skew = _compute_rule_skews(
                con, store, input_tables, targets, validated_rules, pfx, tot_raw, seed, link_type
            )
            total_possible_pairs = compute_total_possible_pairs(con, input_tables, link_type=link_type, store=store)
            cap = total_possible_pairs if eff_prop < 1.0 else None
            results = _assemble_analysis_results(grouped, counts_by_id, counts_by_sql, or_unions, cached_skew, pfx, cap)
            raw_cum = cnt_res[-1].cumulative_pair_count if cnt_res else 0
            cumulative_pair_count = min(raw_cum, cap) if cap is not None else raw_cum
            chart_spec = build_blocking_chart_spec_from_counts(
                cnt_res,
                total_possible_pairs=total_possible_pairs,
                record_sample_proportion=eff_prop,
                raw_records=raw_recs,
            )
            return BlockingAnalyseResponse(
                results=results,
                cumulative_pair_count=cumulative_pair_count,
                cached_pairs_count=cumulative_pair_count,
                total_possible_pairs=total_possible_pairs,
                total_cartesian_pairs=total_possible_pairs,
                chart_spec=chart_spec,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"Blocking rule analysis failed: {exc}"
            ) from exc


def _mb_preview_select(con: Any, alias: str, tbl: str, uid_col: str) -> str:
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
    con: Any, input_tables: dict[str, str], cfg: dict[str, Any]
) -> tuple[str, str, str | None, str | None]:
    first_src, first_tbl = next(iter(input_tables.items()))
    uid_col = resolve_unique_id_col(con, first_tbl, cfg=cfg, source_name=first_src)
    if len(input_tables) == 1:
        return first_tbl, uid_col, None, None
    vn = f"_fuse_mb_prev_{uuid.uuid4().hex[:8]}"
    parts = [
        _mb_preview_select(con, alias, tbl, resolve_unique_id_col(con, tbl, cfg=cfg, source_name=alias))
        for alias, tbl in input_tables.items()
    ]
    con.execute(f"CREATE OR REPLACE TEMP VIEW {escape_identifier(vn)} AS {' UNION ALL BY NAME '.join(parts)}")
    return vn, "__fuse_mb_uid", "source_dataset", vn


def _resolve_mb_preview_inputs(
    con: Any, in_tbl: str, req: MetablockingPreviewRequest, rules: list[BlockingRule], cfg: dict[str, Any]
) -> tuple[list[str], list[str]]:
    avail = {c.lower(): c for c in describe_cols(con, in_tbl) if c}
    if req.block_columns:
        cleaned = [c.strip() for c in req.block_columns if c.strip()]
        if missing := [c for c in cleaned if c.lower() not in avail]:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unknown block_columns for meta-blocking preview: {missing}",
            )
        return [avail[c.lower()] for c in cleaned], []
    block_cols, exact_rules = split_metablocking_rules(con, in_tbl, rules)
    if block_cols or exact_rules:
        return block_cols, exact_rules
    excluded = _excluded_suggestion_cols(cfg)
    return [c for c in avail.values() if not c.startswith("__") and c.lower() not in excluded][:2], []


def _mb_link_type(link_type: str, has_src: bool) -> MetaBlockingLinkType:
    if not has_src:
        return "dedupe_only"
    return (
        "link_only"
        if link_type == "link_only"
        else ("link_and_dedupe" if link_type == "link_and_dedupe" else "dedupe_only")
    )


def _compute_mb_preview(
    con: Any, cfg: dict[str, Any], input_tables: dict[str, str], req: MetablockingPreviewRequest
) -> MetablockingPreviewResponse:
    rules = req.rules if req.rules is not None else parse_blocking_rules(cfg)
    enabled_rules = [r for r in rules if r.enabled]
    link_type = resolve_link_type(cfg, len(input_tables))
    temp_view: str | None = None
    mb_tbl: str | None = None
    try:
        in_tbl, uid_col, src_col, temp_view = _prepare_mb_preview_table(con, input_tables, cfg)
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
            ]
            if (use_explicit_cols or not enabled_rules)
            else validate_rules_or_400(enabled_rules)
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


@router.get("/metablocking", response_model=MetablockingConfig)
def get_metablocking_config(store: ProjectStore = Depends(get_current_store)) -> MetablockingConfig:
    raw = store.read_config().get("metablocking")
    return MetablockingConfig.model_validate(raw) if isinstance(raw, dict) else MetablockingConfig()


@router.put("/metablocking", response_model=MetablockingConfig)
def save_metablocking_config(
    req: MetablockingConfig, store: ProjectStore = Depends(get_current_store)
) -> MetablockingConfig:
    def _mutate(cfg: dict[str, Any]) -> None:
        cfg["metablocking"] = req.model_dump()

    store.update_config(_mutate)
    with contextlib.suppress(Exception):
        store.invalidate_downstream_stages("blocking", reason="Meta-blocking config modified")
    return req


@router.post("/metablocking/preview", response_model=MetablockingPreviewResponse)
def preview_metablocking(
    req: MetablockingPreviewRequest, store: ProjectStore = Depends(get_current_store)
) -> MetablockingPreviewResponse:
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        cfg = store.read_config()
        if not (input_tables := resolve_input_tables(con, cfg)):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No input tables configured or available for meta-blocking preview",
            )
        try:
            return _compute_mb_preview(con, cfg, input_tables, req)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"Meta-blocking preview failed: {exc}"
            ) from exc
