"""Candidate pair counting, Splink chart specs, and block skew diagnostics."""

from __future__ import annotations

import contextlib
import hashlib
import math
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, cast

import splink.blocking_analysis as ba
from splink import DuckDBAPI
from sqlglot import exp as e

from fused_engine import sqlutil as su
from fused_engine.blocking.cache import (
    _clamp_est,
    _lookup_blocking_cache,
    _resolve_cfg_map,
    blocking_cache_prefix,
    total_pairs_from_counts,
    upsert_blocking_cache,
)
from fused_engine.blocking.rules import (
    BlockSkewResult,
    ComparisonCountResult,
    _equi_keys,
    _fmt_side_expr,
    _has_bare_list_intersect,
    _leaf_equi_lr,
    _normalize_blocking_rules,
    _pkg_attr,
    _raw_rule_arrays,
    _resolve_count_uid,
    _sides,
    _tables,
    expand_blocking_rule,
    extract_rule_sql,
    filter_branch_arrays,
    filter_rules_for_tables,
    is_rule_enabled,
)
from fused_engine.splink_layer._compat import drop_created_tables, drop_sdfs, splink_table_names
from fused_engine.splink_layer.settings import _infer_explode_arrays, create_custom_blocking_rule
from fused_engine.splink_layer.slt_scoring import union_proj_exprs, widened_union_cols
from fused_engine.splink_layer.training import (
    SPLINK_BLOCKING_ANALYSIS_LOCK,
    chart_comparisons_from_records,
    compute_splink_n_largest_blocks,
    count_splink_comparisons_from_blocking_rules,
)
from fused_engine.storage.models import BlockingCache

_DEFAULT_SPLINK_COUNT_FN = count_splink_comparisons_from_blocking_rules


def _prepare_count_ctx(con: Any, input_tables: Any, rules: Any, kw: Mapping[str, Any]) -> dict[str, Any]:
    tbls = _tables(con, input_tables)
    prop = kw.get("record_sample_proportion")
    lt = su.normalize_link_mode(kw.get("link_type"))
    store = kw.get("store")
    seed = su.resolve_project_seed(_resolve_cfg_map(kw.get("cfg"), store), kw.get("seed"))
    if prop is not None and not (0.0 < prop <= 1.0):
        raise ValueError(f"record_sample_proportion out of (0, 1]: {prop}")
    prop = prop if (prop and prop < 1.0) else None
    norm = _normalize_blocking_rules(rules)
    all_targets = tbls if lt not in ("dedupe", "dedupe_only") and len(tbls) > 1 else [tbls[0]]
    cnts = [su.count_table_rows(con, t, store) for t in all_targets]
    tot = sum(cnts)
    max_pairs = total_pairs_from_counts(cnts, lt)
    non_empty = [t for t, c in zip(all_targets, cnts, strict=True) if c > 0]
    targets = non_empty or all_targets
    if len(norm) > 1 and (kp := set(filter_rules_for_tables(con, targets, [x[2] for x in norm]))):
        norm = [x for x in norm if x[2] in kp] or norm
    return {
        "norm": norm,
        "all_targets": all_targets,
        "targets": targets,
        "tot": tot,
        "max_pairs": max_pairs,
        "non_empty": non_empty,
        "lt": lt,
        "prop": prop,
        "seed": seed,
        "store": store,
    }


def _count_kwargs(ctx: Mapping[str, Any], con: Any, raw_cfg: Any, raw_uid: Any) -> dict[str, Any]:
    cfg_map = _resolve_cfg_map(raw_cfg, ctx["store"])
    uid_col = _resolve_count_uid(con, ctx["targets"], ctx["lt"], raw_uid, cfg_map)
    prop = ctx["prop"]
    eff_prop = 1.0 if (prop is None or ctx["tot"] < 2_000) else float(prop)
    return {"link_type": ctx["lt"], "unique_id_col": uid_col, "cfg": cfg_map, "record_sample_proportion": eff_prop}


def _prepare_sampled_count_tables(
    raw: Any, use_t: list[str], eff_prop: float, seed: int, lt_splink: str, store: Any
) -> tuple[list[str], list[int], list[int], list[str]]:
    pop_cnts = [su.count_table_rows(raw, t, store) for t in use_t]
    if eff_prop >= 1.0:
        return use_t, pop_cnts, list(pop_cnts), []
    tok = uuid.uuid4().hex[:8]
    # Floor dedupe/link_and_dedupe samples at >=2 rows so smp_pairs >= 1 (PR43-36).
    min_ns = 1 if lt_splink == "link_only" else 2
    sampled, temps, smp_cnts = list[str](), list[str](), list[int]()
    for idx, (t, t_rows) in enumerate(zip(use_t, pop_cnts, strict=True)):
        ns = min(t_rows, max(min_ns, round(eff_prop * t_rows)))
        if t_rows > ns:
            tmp = f"_fuse_bcnt_{idx}_{tok}"
            t_seed = su.derive_table_sample_seed(seed, idx)
            raw.execute(
                f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(tmp)} AS {su.project_select_sql(raw, t)} USING SAMPLE reservoir({ns} ROWS) REPEATABLE ({t_seed})"
            )
            temps.append(tmp)
            sampled.append(tmp)
            smp_cnts.append(ns)
        else:
            sampled.append(t)
            smp_cnts.append(t_rows)
    return sampled, pop_cnts, smp_cnts, temps


def _collect_multi_strata(
    sdfs: list[Any], pop_cnts: Sequence[int], smp_cnts: Sequence[int], lt_splink: str
) -> list[tuple[list[Any], str, float]]:
    strata: list[tuple[list[Any], str, float]] = []
    for i in range(len(sdfs)):
        for j in range(i + 1, len(sdfs)):
            if smp_cnts[i] > 0 and smp_cnts[j] > 0:
                strata.append(
                    ([sdfs[i], sdfs[j]], "link_only", (pop_cnts[i] * pop_cnts[j]) / (smp_cnts[i] * smp_cnts[j]))
                )
        if lt_splink == "link_and_dedupe" and smp_cnts[i] >= 2:
            strata.append(
                ([sdfs[i]], "dedupe_only", (pop_cnts[i] * (pop_cnts[i] - 1)) / (smp_cnts[i] * (smp_cnts[i] - 1)))
            )
    return strata


def _build_count_strata(
    sdfs: list[Any], pop_cnts: Sequence[int], smp_cnts: Sequence[int], lt_splink: str, eff_prop: float
) -> list[tuple[list[Any], str, float]]:
    if eff_prop >= 1.0:
        return [(sdfs, lt_splink, 1.0)]
    if len(sdfs) == 1 or lt_splink == "dedupe_only":
        pop_p = pop_cnts[0] * (pop_cnts[0] - 1) / 2.0
        smp_p = smp_cnts[0] * (smp_cnts[0] - 1) / 2.0
        return [(sdfs[:1], "dedupe_only", (pop_p / smp_p) if smp_p > 0 else 1.0)]
    strata = _collect_multi_strata(sdfs, pop_cnts, smp_cnts, lt_splink)
    if not strata:
        return [(sdfs, lt_splink, 1.0 / (eff_prop**2))]
    w0 = strata[0][2]
    if all(math.isclose(w, w0, rel_tol=1e-9, abs_tol=1e-12) for _, _, w in strata):
        return [(sdfs, lt_splink, w0)]
    return strata


def _synth_fuse_uid_expr(cols_types: Sequence[tuple[str, str]]) -> str:
    for cname, ctype in cols_types:
        if cname.lower() == "__row" and "INT" in ctype.upper():
            return f"CAST({su.escape_identifier(cname)} AS BIGINT) AS __fuse_uid"
    order_cols = ", ".join(f"{su.escape_identifier(cname)} ASC NULLS LAST" for cname, _ in cols_types)
    return f"row_number() OVER (ORDER BY {order_cols}) AS __fuse_uid" if order_cols else "1::BIGINT AS __fuse_uid"


def _register_shared_count_sdfs(
    raw: Any, api: DuckDBAPI, use_t: list[str], ckw: Mapping[str, Any]
) -> tuple[list[Any], str]:
    tok = uuid.uuid4().hex[:8]
    t_desc = {
        t: [(str(r[0]), str(r[1])) for r in raw.execute(f"DESCRIBE {su.escape_identifier(t)}").fetchall()]
        for t in use_t
    }
    cfg = ckw.get("cfg") if isinstance(ckw.get("cfg"), Mapping) else None
    uid_col = str(
        ckw.get("unique_id_col") or (su.resolve_unique_id_col(raw, use_t[0], cfg) if cfg is not None else "unique_id")
    )
    t_col_sets = [{c.lower() for c, _ in t_desc[t]} for t in use_t]
    synth_uid = uid_col.lower() == "__fuse_uid" or not all(uid_col.lower() in cs for cs in t_col_sets)
    eff_in = "__fuse_uid" if synth_uid else uid_col
    if len(use_t) > 1 or synth_uid:
        base_skip: frozenset[str] = frozenset({"__fuse_uid"}) if synth_uid else frozenset()
        union_cols = widened_union_cols(
            raw, use_t, t_desc, skip_col_low=frozenset({"source_dataset"}) | base_skip
        ) or widened_union_cols(raw, use_t, t_desc, skip_col_low=base_skip or None)
        sdfs: list[Any] = []
        for i, t in enumerate(use_t):
            exprs = union_proj_exprs(union_cols, t_desc[t])
            if synth_uid:
                exprs.insert(0, _synth_fuse_uid_expr(t_desc[t]))
            sdfs.append(
                api.register(
                    raw.sql(f"SELECT {', '.join(exprs)} FROM {su.escape_identifier(t)}"),  # noqa: S608
                    dataset_display_name=t,
                    table_name=f"_fuse_ba_{i}_{tok}",
                )
            )
        return sdfs, ("__fuse_uid" if synth_uid else union_cols[eff_in.lower()][0])
    eff_uid = next((c for c, _ in t_desc[use_t[0]] if c.lower() == eff_in.lower()), eff_in)
    return [
        api.register(raw.table(t), dataset_display_name=t, table_name=f"_fuse_ba_{i}_{tok}")
        for i, t in enumerate(use_t)
    ], eff_uid


def _scale_count_records(
    recs: list[dict[str, Any]], scale: float, eff_prop: float, max_pairs: int
) -> list[dict[str, Any]]:
    if eff_prop >= 1.0:
        return recs
    out: list[dict[str, Any]] = []
    cum = 0
    for r in recs:
        marg = round(int(r.get("marginal_comparison_count") or 0) * scale)
        cum += marg
        out.append(
            {
                **r,
                "marginal_comparison_count": marg,
                "cumulative_comparison_count": cum,
                "total_possible_comparison_count": max_pairs,
                "record_sample_proportion": eff_prop,
                "is_estimate": True,
            }
        )
    return out


def _eval_rules_on_shared_sdfs(
    raw: Any,
    api: DuckDBAPI,
    strata: Sequence[tuple[list[Any], str, float]],
    keep: set[str],
    srules: Sequence[Any],
    eff_uid: str,
    eff_prop: float,
    max_pairs: int,
) -> list[dict[str, Any]]:
    brs = [
        create_custom_blocking_rule(r["blocking_rule"], arrays_to_explode=r.get("arrays_to_explode"))
        if isinstance(r, dict)
        else create_custom_blocking_rule(str(r))
        for r in srules
    ]
    if len(strata) == 1:
        st_sdfs, st_lt, st_w = strata[0]
        try:
            with SPLINK_BLOCKING_ANALYSIS_LOCK:
                raw_recs = cast(
                    "list[dict[str, Any]]",
                    ba.count_comparisons_from_blocking_rules(
                        st_sdfs if len(st_sdfs) > 1 else st_sdfs[0],
                        blocking_rules=brs,
                        link_type=cast("Any", st_lt),
                        unique_id_column_name=eff_uid,
                        record_sample_proportion=1.0,
                    ),
                )
            return _scale_count_records(raw_recs, st_w, eff_prop, max_pairs)
        finally:
            with contextlib.suppress(Exception):
                raw.unregister("result_df")
            su.drop_rel(raw, "result_df")
            drop_created_tables(raw, api, keep=keep)
    # Stratified Horvitz-Thompson summation across heterogeneous table-pair sampling fractions (PR43-26).
    base_recs: list[dict[str, Any]] = []
    marg_totals: list[float] = []
    for st_sdfs, st_lt, st_w in strata:
        try:
            with SPLINK_BLOCKING_ANALYSIS_LOCK:
                st_recs = cast(
                    "list[dict[str, Any]]",
                    ba.count_comparisons_from_blocking_rules(
                        st_sdfs if len(st_sdfs) > 1 else st_sdfs[0],
                        blocking_rules=brs,
                        link_type=cast("Any", st_lt),
                        unique_id_column_name=eff_uid,
                        record_sample_proportion=1.0,
                    ),
                )
            if not base_recs:
                base_recs = [dict(r) for r in st_recs]
                marg_totals = [0.0] * len(st_recs)
            for idx, r in enumerate(st_recs):
                marg_totals[idx] += int(r.get("marginal_comparison_count") or 0) * st_w
        finally:
            with contextlib.suppress(Exception):
                raw.unregister("result_df")
            su.drop_rel(raw, "result_df")
            drop_created_tables(raw, api, keep=keep)
    out: list[dict[str, Any]] = []
    cum = 0
    for r, mt in zip(base_recs, marg_totals, strict=True):
        marg = round(mt)
        cum += marg
        out.append(
            {
                **r,
                "marginal_comparison_count": marg,
                "cumulative_comparison_count": cum,
                "total_possible_comparison_count": max_pairs,
                "record_sample_proportion": eff_prop,
                "is_estimate": True,
            }
        )
    return out


def _count_with_shared_sdfs(
    con: Any,
    ctx: Mapping[str, Any],
    norm: list[tuple[str, str, str, Any, str]],
    misses: list[int],
    ckw: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    raw: Any = getattr(con, "_raw", con)
    api = DuckDBAPI(connection=raw)
    lt_in = su.normalize_link_mode(ckw.get("link_type"))
    targets: list[str] = list(ctx["targets"])
    multi = lt_in in ("link", "link_only", "link_and_dedupe") and len(targets) >= 2
    lt_splink: Any = ("link_only" if lt_in == "link" else lt_in) if multi else "dedupe_only"
    eff_prop = float(ckw["record_sample_proportion"])
    max_pairs = int(ctx["max_pairs"])
    sampled_t, pop_cnts, smp_cnts, temp_tbls = _prepare_sampled_count_tables(
        raw, targets if multi else targets[:1], eff_prop, int(ctx["seed"]), lt_splink, ctx["store"]
    )
    sdfs: list[Any] = []
    try:
        sdfs, eff_uid = _register_shared_count_sdfs(raw, api, sampled_t, ckw)
        strata = _build_count_strata(sdfs, pop_cnts, smp_cnts, lt_splink, eff_prop)
        keep = splink_table_names(api) | {str(getattr(s, "physical_name", "")) for s in sdfs}
        crecs = _eval_rules_on_shared_sdfs(
            raw, api, strata, keep, [sr for _, _, _, sr, _ in norm], eff_uid, eff_prop, max_pairs
        )
        miss_recs = {
            i: (
                single[0]
                if (
                    single := _eval_rules_on_shared_sdfs(
                        raw, api, strata, keep, [norm[i][3]], eff_uid, eff_prop, max_pairs
                    )
                )
                else {}
            )
            for i in misses
        }
        return crecs, miss_recs
    finally:
        drop_sdfs(*sdfs, force=True)
        drop_created_tables(raw, api)
        for tmp in temp_tbls:
            su.drop_rel(raw, tmp)


def _is_replaced_count_fn(fn: Any) -> bool:
    return fn is not _DEFAULT_SPLINK_COUNT_FN and getattr(fn, "_mock_wraps", None) is None


def _run_count_queries(
    con: Any,
    ctx: Mapping[str, Any],
    norm: list[tuple[str, str, str, Any, str]],
    hs: list[str],
    hit: dict[int, int],
    pfx: str,
    ckw: Mapping[str, Any],
) -> tuple[list[ComparisonCountResult], list[dict[str, Any]]]:
    fn = _pkg_attr("count_splink_comparisons_from_blocking_rules", count_splink_comparisons_from_blocking_rules)
    is_sampled = float(ckw["record_sample_proportion"]) < 1.0
    cap = int(ctx["max_pairs"]) if is_sampled else None
    misses = [i for i in range(1, len(norm)) if i not in hit]
    if (misses or is_sampled) and not _is_replaced_count_fn(fn):
        crecs, miss_recs = _count_with_shared_sdfs(con, ctx, norm, misses, ckw)
    else:
        crecs = fn(con, ctx["targets"], [sr for _, _, _, sr, _ in norm], **ckw)
        miss_recs = {i: (fn(con, ctx["targets"], [norm[i][3]], **ckw) or [{}])[0] for i in misses}
    res: list[ComparisonCountResult] = []
    wr: list[BlockingCache] = []
    for i, (rid, rsql, _esql, _srule, fp) in enumerate(norm):
        rec = crecs[i] if i < len(crecs) else {}
        cum = _clamp_est(max(0, int(rec.get("cumulative_comparison_count") or 0)), cap)
        if i not in hit:
            d0 = rec if i == 0 else miss_recs.get(i, {})
            k = "marginal_comparison_count" if i == 0 else "cumulative_comparison_count"
            hit[i] = _clamp_est(max(0, int(d0.get(k, cum if i == 0 else 0) or 0)), cap)
            wr.append(BlockingCache(rule_hash=hs[i], input_fingerprint=f"{pfx}|{fp}", est_pairs=hit[i]))
        res.append(ComparisonCountResult(rid, rsql, _clamp_est(hit[i], cap), cum))
    upsert_blocking_cache(ctx["store"], wr)
    return res, crecs


def count_or_rule_union(con: Any, input_tables: Any, branches: Sequence[Any], **kw: Any) -> int:
    ctx = _prepare_count_ctx(con, input_tables, branches, kw)
    norm = ctx["norm"]
    if not norm or not ctx["tot"] or (ctx["lt"] in ("link", "link_only") and len(ctx["non_empty"]) < 2):
        return 0
    ckw = _count_kwargs(ctx, con, kw.get("cfg"), kw.get("unique_id_col"))
    cap = int(ctx["max_pairs"]) if float(ckw["record_sample_proportion"]) < 1.0 else None
    pfx = blocking_cache_prefix(
        ctx["all_targets"], ctx["lt"], ctx["prop"], ctx["seed"], ctx["tot"], con=con, store=ctx["store"]
    )
    fp = "||OR||".join(x[4] for x in norm)
    h = hashlib.sha256(f"{pfx}|{fp}".encode()).hexdigest()
    if 0 in (hit := _lookup_blocking_cache(ctx["store"], [h])):
        return _clamp_est(hit[0], cap)
    fn = _pkg_attr("count_splink_comparisons_from_blocking_rules", count_splink_comparisons_from_blocking_rules)
    if float(ckw["record_sample_proportion"]) < 1.0 and not _is_replaced_count_fn(fn):
        crecs, _ = _count_with_shared_sdfs(con, ctx, norm, [], ckw)
    else:
        crecs = fn(con, ctx["targets"], [sr for _, _, _, sr, _ in norm], **ckw)
    est = _clamp_est(max(0, int((crecs[-1] if crecs else {}).get("cumulative_comparison_count") or 0)), cap)
    upsert_blocking_cache(ctx["store"], [BlockingCache(rule_hash=h, input_fingerprint=f"{pfx}|{fp}", est_pairs=est)])
    return est


def count_comparisons_with_records(
    con: Any, input_tables: Any, rules: Any, **kw: Any
) -> tuple[list[ComparisonCountResult], list[dict[str, Any]] | None, int, float]:
    ctx = _prepare_count_ctx(con, input_tables, rules, kw)
    norm, lt, tot, non_empty = ctx["norm"], ctx["lt"], ctx["tot"], ctx["non_empty"]
    if not norm:
        return [], None, 0, 1.0
    if not tot or (lt in ("link", "link_only") and len(non_empty) < 2):
        return [ComparisonCountResult(i, s, 0, 0) for i, s, _, _, _ in norm], None, 0, 1.0
    pfx = blocking_cache_prefix(ctx["all_targets"], lt, ctx["prop"], ctx["seed"], tot, con=con, store=ctx["store"])
    hs = [hashlib.sha256(f"{pfx}|{fp}".encode()).hexdigest() for _, _, _, _, fp in norm]
    hit = _lookup_blocking_cache(ctx["store"], hs)
    ckw = _count_kwargs(ctx, con, kw.get("cfg"), kw.get("unique_id_col"))
    eff_prop = float(ckw["record_sample_proportion"])
    cap = int(ctx["max_pairs"]) if eff_prop < 1.0 else None
    if len(norm) == 1 and 0 in hit:
        clamped = _clamp_est(hit[0], cap)
        return [ComparisonCountResult(norm[0][0], norm[0][1], clamped, clamped)], None, tot, eff_prop
    res, crecs = _run_count_queries(con, ctx, norm, hs, hit, pfx, ckw)
    return res, crecs, tot, eff_prop


def count_comparisons(con: Any, input_tables: Any, rules: Any, **kw: Any) -> list[ComparisonCountResult]:
    res, _, _, _ = count_comparisons_with_records(con, input_tables, rules, **kw)
    return res


def build_blocking_chart_spec_from_counts(
    counts: Sequence[ComparisonCountResult],
    *,
    total_possible_pairs: int,
    record_sample_proportion: float = 1.0,
    raw_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if not counts or total_possible_pairs <= 0:
        return None
    if raw_records and len(raw_records) == len(counts):
        return chart_comparisons_from_records(raw_records)
    records: list[dict[str, Any]] = []
    prev_cum = 0
    for idx, item in enumerate(counts):
        cum = max(prev_cum, int(item.cumulative_pair_count))
        records.append(
            {
                "blocking_rule": item.rule_sql,
                "marginal_comparison_count": max(0, cum - prev_cum),
                "cumulative_comparison_count": cum,
                "total_possible_comparison_count": int(total_possible_pairs),
                "match_key": idx,
                "record_sample_proportion": float(record_sample_proportion),
                "is_estimate": float(record_sample_proportion) < 1.0,
            }
        )
        prev_cum = cum
    return chart_comparisons_from_records(records)


def _expr_valid_sql(node: Any, qual: str | None, avail: set[str] | None) -> str:
    cols = {c.name.lower() for c in node.find_all(e.Column) if _sides(c)}
    if not cols or (avail is not None and not (cols <= avail)):
        return ""
    k = _fmt_side_expr(node, qual)
    return f"({k} IS NOT NULL AND CAST({k} AS VARCHAR) NOT IN ('NULL','null','None',''))"


def _tree_skew_where(
    b: Any, explode: set[str] | None, side: str | None, qual: str | None, avail: set[str] | None
) -> str:
    n = b.unnest() if hasattr(b, "unnest") else b
    if isinstance(n, e.And):
        ps = list(dict.fromkeys(p for x in (n.left, n.right) if (p := _tree_skew_where(x, explode, side, qual, avail))))
        return " AND ".join(ps)
    if isinstance(n, e.Or):
        if not (_equi_keys(n.left, explode) and _equi_keys(n.right, explode)):
            return ""
        ps = list(dict.fromkeys(p for x in (n.left, n.right) if (p := _tree_skew_where(x, explode, side, qual, avail))))
        return ps[0] if len(ps) == 1 else (f"({' OR '.join(ps)})" if ps else "")
    if isinstance(n, e.Not) or (lr := _leaf_equi_lr(n, explode)) is None:
        return ""
    cands = lr[0] if side == "l" else (lr[1] if side == "r" else [*lr[0], *lr[1]])
    ps = list(dict.fromkeys(p for x in cands if (p := _expr_valid_sql(x, qual, avail))))
    return ps[0] if len(ps) == 1 else (f"({' OR '.join(ps)})" if ps else "")


def _build_skew_where(
    tree: Any, exp_set: set[str], targets: str | list[str], lt: str, t_cols: list[set[str]]
) -> str | list[str]:
    if isinstance(targets, list) and len(targets) >= 3:
        return [_tree_skew_where(tree, exp_set, None, None, tc) for tc in t_cols]
    if isinstance(targets, list) and len(targets) == 2:
        two_link = lt in ("link", "link_only")
        wl = _tree_skew_where(tree, exp_set, "l" if two_link else None, "l", t_cols[0])
        wr = _tree_skew_where(tree, exp_set, "r" if two_link else None, "r", t_cols[1])
        return " AND ".join(w for w in (wl, wr) if w)
    return _tree_skew_where(tree, exp_set, None, None, t_cols[0])


def _run_skew_blocks(
    con: Any, targets: str | list[str], wv: str | list[str], norm_sql: str, n_keys: int, **kw: Any
) -> list[tuple[str, int]]:
    if isinstance(wv, str):
        return compute_splink_n_largest_blocks(con, targets, norm_sql, wv, n_keys, **kw)
    tbl_list = [targets] if isinstance(targets, str) else targets
    raw, tok, views, run_tbls = getattr(con, "_raw", con), uuid.uuid4().hex[:8], list[str](), list[str]()
    try:
        for i, (t, w) in enumerate(zip(tbl_list, wv, strict=True)):
            if w:
                v = f"_fuse_skw_{i}_{tok}"
                raw.execute(
                    f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(v)} AS {su.project_select_sql(raw, t)} WHERE {w}"
                )
                views.append(v)
                run_tbls.append(v)
            else:
                run_tbls.append(t)
        return compute_splink_n_largest_blocks(con, run_tbls, norm_sql, "", n_keys, **kw)
    finally:
        for v in views:
            su.drop_rel(raw, v)


def detect_block_skew(
    con: Any, input_tables: Any, rule: Any, limit: int = 10, link_type: str = "link_and_dedupe"
) -> list[BlockSkewResult]:
    if limit <= 0 or not is_rule_enabled(rule):
        return []
    tbls, lt = _tables(con, input_tables), su.normalize_link_mode(link_type)
    if lt in ("link", "link_only") and len(tbls) < 2:
        return []
    targets: str | list[str] = tbls if (len(tbls) > 1 and lt not in ("dedupe", "dedupe_only")) else tbls[0]
    if not (branches := expand_blocking_rule(rule)):
        raise ValueError(f"Blocking rule '{extract_rule_sql(rule)}' is invalid or lacks an equi-join predicate")
    t_cols = [
        {c.lower() for c in su.describe_cols(con, t)} for t in ([targets] if isinstance(targets, str) else targets)
    ]
    out: list[BlockSkewResult] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for branch in branches:
        bsql = extract_rule_sql(branch)
        if not (tree := su.normalize_lr_suffix_ast(bsql)) or _has_bare_list_intersect(tree):
            raise ValueError(f"Blocking rule '{bsql}' is invalid or lacks an equi-join predicate")
        raw = _raw_rule_arrays(branch)
        arr = filter_branch_arrays(bsql, raw if raw is not None else _infer_explode_arrays(tree)) or []
        exp_set = {su.unquote_identifier(str(c)).lower() for c in arr}
        if not (keys := _equi_keys(tree, exp_set)):
            raise ValueError(f"Blocking rule '{bsql}' is invalid or lacks an equi-join predicate")
        norm_sql = str(tree.sql("duckdb"))
        sig = (norm_sql, tuple(arr))
        if sig in seen:
            continue
        seen.add(sig)
        wv = _build_skew_where(tree, exp_set, targets, lt, t_cols)
        rows = _run_skew_blocks(
            con, targets, wv, norm_sql, len(keys), n_largest=limit, arrays_to_explode=arr, link_type=lt
        )
        out.extend(BlockSkewResult(k, sz) for k, sz in rows)
    return sorted(out, key=lambda r: (-r.block_size, r.block_key))[:limit]
