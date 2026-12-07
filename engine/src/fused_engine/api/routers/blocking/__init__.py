"""Blocking router: blocking rules configuration, validation, suggestions, and pair analysis."""

from __future__ import annotations

import contextlib
import logging
import uuid
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, HTTPException, status

from fused_engine.api.deps import get_current_store, parse_blocking_rules, prob, save_config_models, verify_token
from fused_engine.api.routers.blocking.metablocking import _compute_mb_preview, _excluded_suggestion_cols
from fused_engine.api.routers.blocking.metablocking import estimate_suggestion_pairs as estimate_suggestion_pairs
from fused_engine.blocking import (
    ComparisonCountResult,
    blocking_cache_prefix,
    blocking_rule_cache_key,
    build_blocking_chart_spec_from_counts,
    compute_total_possible_pairs,
    count_comparisons_with_records,
    count_or_rule_union,
    detect_block_skew,
    filter_branch_arrays,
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
    count_table_rows,
    derive_table_sample_seed,
    describe_cols,
    drop_rel,
    escape_identifier,
    project_select_sql,
    resolve_input_tables,
    resolve_link_type,
    resolve_project_seed,
    split_top_level_or_rules,
)
from fused_engine.storage.models import BlockingCache
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from fused_engine.api.deps import DuckCon

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/blocking", tags=["Blocking"], dependencies=[Depends(verify_token)])
_SKEW_SAMPLE_LIMIT = 500_000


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
    con: DuckCon, input_tables: dict[str, str], targets: list[str], total_rows: int, seed: int, store: ProjectStore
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
    con: DuckCon,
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
    con: DuckCon,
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
            return _compute_mb_preview(con, cfg, input_tables, req, validate_rules=validate_rules_or_400)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"Meta-blocking preview failed: {exc}"
            ) from exc
