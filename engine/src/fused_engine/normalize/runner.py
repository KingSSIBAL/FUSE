"""Normalization materialization plans, preview, and checkpointed normalization jobs."""

from __future__ import annotations

import logging
import time
import zlib
from collections.abc import Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine.libraries import SynonymStore
from fused_engine.normalize.compiler import (
    DISTINCT_EVAL_OPS,
    MacroCompiler,
    _can_pushdown_distinct,
    _has_custom_sql_step,
    _only_raw_val_col,
    _pkg_attr,
    _resolve_macro_synonyms,
    _validate_macro_steps,
    normalize_step_type,
)
from fused_engine.normalize.org_signature import (
    ORG_SIMHASH_STEP,
    is_org_simhash_macro,
    plan_org_simhash_sql,
    preview_org_simhash,
)
from fused_engine.normalize.pyarrow_exec import (
    _apply_pyarrow_macro,
    _compile_pyarrow_plan,
    _distinct_source_sql,
    _eval_plan_on_chunk,
    _macro_needs_pyarrow,
    _pyarrow_ops_for_cursor,
)
from fused_engine.normalize.rare_tokens import (
    is_rare_token_idf_macro,
    plan_rare_token_idf_sql,
    preview_rare_token_idf,
    validate_rare_token_idf_macro,
)
from fused_engine.schemas import JobContext, MacroDefinition, MacroPreviewResponse, MacroPreviewRow
from fused_engine.sqlutil import (
    SAFE_IDENTIFIER_REGEX,
    escape_identifier,
    invalidate_tf_cache,
    open_ephemeral_duckdb,
    register_sql_macros,
    resolve_link_type,
    table_exists,
)
from fused_engine.storage.store import register_phonetic_udfs

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def _plan_sql_macro(
    cur: Any | None,
    idx: int,
    m: MacroDefinition,
    me: str,
    src_from: str,
    rt: float | None,
    ddls: list[str],
    jns: list[str],
    drops: list[str],
    d_by: dict[str, tuple[str, str]],
) -> str:
    ic, oc, rv, nv = (
        m.input_column.lower(),
        m.output_column.lower(),
        escape_identifier("__raw_val"),
        escape_identifier("__norm_val"),
    )
    en_ops = (normalize_step_type(s.type) for s in m.steps or () if getattr(s, "enabled", True))
    may_pd = _only_raw_val_col(m) and (
        (rt is not None and rt < 0.25) or _has_custom_sql_step(m) or not DISTINCT_EVAL_OPS.isdisjoint(en_ops)
    )
    ce = MacroCompiler.compile(m, rv) if may_pd else ""
    if may_pd and _can_pushdown_distinct(m, ce, rt):
        dt = escape_identifier(f"__dict_{idx}_{abs(hash(m.id)) % 100000}")
        sq = f"({_distinct_source_sql(ic, me, src_from, rv, jns, d_by)}) AS __dr"
        val_expr = ce if _has_custom_sql_step(m) else f"CASE WHEN {rv} IS NULL THEN NULL ELSE {ce} END"
        ddl = f"CREATE OR REPLACE TEMP TABLE {dt} AS SELECT DISTINCT {rv}, {val_expr} AS {nv} FROM {sq};"  # noqa: S608
        drops.append(f"DROP TABLE IF EXISTS {dt};")
        cur.execute(ddl) if cur is not None else ddls.append(ddl)
        jns.append(f"LEFT JOIN {dt} ON ({me}) IS NOT DISTINCT FROM {dt}.{rv}")
        d_by[oc] = (dt, nv)
        return f"{dt}.{nv}"
    if ic in d_by and _only_raw_val_col(m):
        d_by[oc] = (d_by[ic][0], MacroCompiler.compile(m, d_by[ic][1]))
    else:
        d_by.pop(oc, None)
    return MacroCompiler.compile(m, me)


def _can_stream_norm_parquet(store: Any) -> bool:
    return (
        store is not None
        and not getattr(store, "in_memory", False)
        and callable(getattr(store, "write_parquet_atomic", None))
    )


def _write_norm_parquet(store: Any, cur: Any, src: str, select_sql: str, target_name: str | None = None) -> int | None:
    if not SAFE_IDENTIFIER_REGEX.match(src):
        raise ValueError(f"Invalid source identifier: '{src}'")
    nt = target_name or f"norm_{src}"
    try:
        res = store.write_parquet_atomic(select_sql, store.cache_dir / f"{nt}.parquet", con=cur, mount_view_as=nt)
        return res if isinstance(res, int) else None
    except Exception as e:
        logging.getLogger(__name__).error("Failed to persist norm cache for '%s': %s", src, e)
        if hasattr(store, "cache_dir"):
            for tf in store.cache_dir.glob(f"{nt}.parquet.*.tmp"):
                with suppress(Exception):
                    tf.unlink(missing_ok=True)
        raise


def _source_from_clause(source_name: str, raw_columns: Sequence[str], need_row_id: bool) -> tuple[str, bool]:
    ei = escape_identifier
    st, sa, rw = ei(f"src_{source_name}"), ei("src"), ei("__row")
    has_row = any(c.lower() == "__row" for c in raw_columns)
    if has_row or not need_row_id:
        return f"{st} AS {sa}", has_row
    cols_sql = ", ".join(f"{sa}.{ei(c)}" for c in raw_columns)
    return (
        f"(SELECT row_number() OVER (ORDER BY {cols_sql}) AS {rw}, {cols_sql} FROM {st} AS {sa}) AS {sa}",  # noqa: S608
        True,
    )


def _resolve_source_column_sql(
    cur: Any, source_name: str, target_col_low: str, upstream_macros: Sequence[MacroDefinition], pa_ops: frozenset[str]
) -> str | None:
    ste = escape_identifier(f"src_{source_name}")
    try:
        cols = [str(d[0]) for d in cur.execute(f"DESCRIBE {ste}").fetchall()]
    except Exception:
        return None
    expr_map: dict[str, str] = {c.lower(): escape_identifier(c) for c in cols}
    for um in upstream_macros:
        if is_rare_token_idf_macro(um) or is_org_simhash_macro(um) or _macro_needs_pyarrow(um, pa_ops):
            continue
        ic_low = um.input_column.lower()
        if ic_low in expr_map:
            expr_map[um.output_column.lower()] = MacroCompiler.compile(um, expr_map[ic_low])
    return expr_map.get(target_col_low)


def _rare_token_corpus_sql(
    cur: Any | None,
    m: MacroDefinition,
    pre_macro: MacroDefinition | None,
    upstream_macros: Sequence[MacroDefinition],
    pa_ops: frozenset[str],
    corpus_sources: Sequence[str] | None,
) -> str | None:
    if cur is None or not corpus_sources or len(corpus_sources) < 2:
        return None
    if pre_macro is not None and _macro_needs_pyarrow(pre_macro, pa_ops):
        return None
    branches: list[str] = []
    ic_low = m.input_column.lower()
    for s_name in corpus_sources:
        col_expr = _resolve_source_column_sql(cur, s_name, ic_low, upstream_macros, pa_ops)
        if col_expr is None:
            continue
        if pre_macro is not None:
            col_expr = MacroCompiler.compile(pre_macro, col_expr)
        ste = escape_identifier(f"src_{s_name}")
        branches.append(
            f'SELECT CAST({col_expr} AS VARCHAR) AS "__txt" FROM {ste} WHERE ({col_expr}) IS NOT NULL'  # noqa: S608
        )
    return "\nUNION ALL\n".join(branches) if len(branches) >= 2 else None


def _plan_rare_token_macro(
    cur: Any | None,
    idx: int,
    m: MacroDefinition,
    me: str,
    src_from: str,
    sa: str,
    pa_ops: frozenset[str],
    ddls: list[str],
    jns: list[str],
    drops: list[str],
    d_by: dict[str, tuple[str, str]],
    *,
    check_cancelled: Callable[[], None] | None = None,
    corpus_sources: Sequence[str] | None = None,
    upstream_macros: Sequence[MacroDefinition] = (),
    link_type: str | None = None,
) -> str:
    _validate_macro_steps(m)
    pre_steps, rt_step = validate_rare_token_idf_macro(m)
    in_expr = me
    pre_macro: MacroDefinition | None = None
    if pre_steps:
        pre_macro = m.model_copy(update={"output_column": f"{m.output_column}__pre", "steps": pre_steps})
        if cur is not None and _macro_needs_pyarrow(pre_macro, pa_ops):
            in_expr, _ = _apply_pyarrow_macro(
                cur, idx, pre_macro, me, src_from, pa_ops, jns, drops, d_by, check_cancelled=check_cancelled
            )
        else:
            in_expr = MacroCompiler.compile(pre_macro, me)
    source_from_sql = f"{src_from}\n{'\n'.join(jns)}" if jns else src_from
    df_corpus_sql = _rare_token_corpus_sql(cur, m, pre_macro, upstream_macros, pa_ops, corpus_sources)
    rt_name = f"__rt_{idx}_{zlib.crc32(m.id.encode()) % 100000}"
    ddl_sql, join_sql, val_expr, drop_sql = plan_rare_token_idf_sql(
        rt_name,
        source_from_sql,
        f"{sa}.{escape_identifier('__row')}",
        in_expr,
        rt_step.params,
        df_corpus_from_sql=df_corpus_sql,
        link_type=link_type,
    )
    drops.append(drop_sql)
    if cur is not None:
        if check_cancelled is not None:
            check_cancelled()
        cur.execute(ddl_sql)
    else:
        ddls.append(ddl_sql)
    jns.append(join_sql)
    d_by.pop(m.output_column.lower(), None)
    return val_expr


def _org_simhash_distinct_sql(
    m: MacroDefinition,
    in_expr: str,
    pre_macro: MacroDefinition | None,
    pre_d_by: tuple[str, str] | None,
    src_from: str,
    jns: Sequence[str],
    d_by: Mapping[str, tuple[str, str]],
) -> str:
    rv = escape_identifier("__raw_val")
    if pre_d_by is not None:
        return f"SELECT DISTINCT {pre_d_by[1]} AS {rv} FROM {pre_d_by[0]}"  # noqa: S608
    ic_low = m.input_column.lower()
    if ic_low in d_by and (pre_macro is None or _only_raw_val_col(pre_macro)):
        src_col = d_by[ic_low][1] if pre_macro is None else MacroCompiler.compile(pre_macro, d_by[ic_low][1])
        return f"SELECT DISTINCT {src_col} AS {rv} FROM {d_by[ic_low][0]}"  # noqa: S608
    js = f"\n{'\n'.join(jns)}" if jns else ""
    return f"SELECT DISTINCT {in_expr} AS {rv} FROM {src_from}{js}"  # noqa: S608


def _plan_org_simhash_macro(
    cur: Any | None,
    idx: int,
    m: MacroDefinition,
    me: str,
    src_from: str,
    pa_ops: frozenset[str],
    ddls: list[str],
    jns: list[str],
    drops: list[str],
    d_by: dict[str, tuple[str, str]],
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> str:
    _validate_macro_steps(m)
    enabled = [s for s in (m.steps or ()) if getattr(s, "enabled", True)]
    pre_steps = [s for s in enabled if normalize_step_type(s.type) != ORG_SIMHASH_STEP]
    in_expr, pre_macro, pre_d_by = me, None, None
    if pre_steps:
        pre_macro = m.model_copy(update={"output_column": f"{m.output_column}__pre", "steps": pre_steps})
        if cur is not None and _macro_needs_pyarrow(pre_macro, pa_ops):
            in_expr, pre_d_by = _apply_pyarrow_macro(
                cur, idx, pre_macro, me, src_from, pa_ops, jns, drops, d_by, check_cancelled=check_cancelled
            )
        else:
            in_expr = MacroCompiler.compile(pre_macro, me)
    distinct_sql = _org_simhash_distinct_sql(m, in_expr, pre_macro, pre_d_by, src_from, jns, d_by)
    if cur is not None and check_cancelled is not None:
        check_cancelled()
    return plan_org_simhash_sql(cur, idx, m, in_expr, distinct_sql, ddls, jns, drops, d_by)


def _build_norm_select_sql(
    source_name: str,
    raw_columns: Sequence[str],
    ovw_low: set[str],
    jns: Sequence[str],
    drv: Mapping[str, str],
    *,
    src_from: str | None = None,
    has_row_override: bool | None = None,
) -> str:
    ei = escape_identifier
    st, sa, rw = ei(f"src_{source_name}"), ei("src"), ei("__row")
    has_row = any(c.lower() == "__row" for c in raw_columns) if has_row_override is None else has_row_override
    ord_cols = ", ".join(f"{sa}.{ei(c)}" for c in raw_columns)
    ord_sql = f"ORDER BY {ord_cols}" if ord_cols else ""
    rc = f"    {sa}.{rw}" if has_row else f"    row_number() OVER ({ord_sql}) AS {rw}"
    skip = {*ovw_low, "__row"}
    raw_p = (f"    {sa}.{ei(c)}" for c in raw_columns if c.lower() not in skip)
    ps, js = ",\n".join([rc, *raw_p, *drv.values()]), (f"\n{'\n'.join(jns)}" if jns else "")
    from_clause = src_from if src_from is not None else f"{st} AS {sa}"
    return f"SELECT\n{ps}\nFROM {from_clause}{js}"


def _exec_norm_plan(cur: Any, source_name: str, select_sql: str, target_name: str, store: Any) -> int | None:
    if _can_stream_norm_parquet(store):
        return _write_norm_parquet(store, cur, source_name, select_sql, target_name=target_name)
    cur.execute(f"CREATE OR REPLACE TABLE {escape_identifier(target_name)} AS\n{select_sql};")
    return None


def _norm_plan_maps(
    raw_columns: Sequence[str], ord_m: Sequence[MacroDefinition], rts: Mapping[str, float] | None
) -> tuple[dict[str, str], set[str], dict[str, float]]:
    raw_map = {c.lower(): c for c in raw_columns}
    ovw_low = {m.output_column.lower() for m in ord_m}
    rts_ci = {k.lower(): v for k, v in (rts or {}).items()}
    return raw_map, ovw_low, rts_ci


def _plan_one_macro(
    cur: Any | None,
    idx: int,
    m: MacroDefinition,
    me: str,
    src_from: str,
    sa: str,
    rt: float | None,
    pa_ops: frozenset[str],
    ddls: list[str],
    jns: list[str],
    drops: list[str],
    d_by: dict[str, tuple[str, str]],
    *,
    check_cancelled: Callable[[], None] | None = None,
    corpus_sources: Sequence[str] | None = None,
    upstream_macros: Sequence[MacroDefinition] = (),
    link_type: str | None = None,
) -> str:
    if is_rare_token_idf_macro(m):
        return _plan_rare_token_macro(
            cur,
            idx,
            m,
            me,
            src_from,
            sa,
            pa_ops,
            ddls,
            jns,
            drops,
            d_by,
            check_cancelled=check_cancelled,
            corpus_sources=corpus_sources,
            upstream_macros=upstream_macros,
            link_type=link_type,
        )
    if is_org_simhash_macro(m):
        return _plan_org_simhash_macro(
            cur, idx, m, me, src_from, pa_ops, ddls, jns, drops, d_by, check_cancelled=check_cancelled
        )
    if cur is not None and _macro_needs_pyarrow(m, pa_ops):
        _validate_macro_steps(m)
        ome, next_d_by = _apply_pyarrow_macro(
            cur, idx, m, me, src_from, pa_ops, jns, drops, d_by, check_cancelled=check_cancelled
        )
        oc_low = m.output_column.lower()
        if next_d_by is not None:
            d_by[oc_low] = next_d_by
        else:
            d_by.pop(oc_low, None)
        return ome
    return _plan_sql_macro(cur, idx, m, me, src_from, rt, ddls, jns, drops, d_by)


def _run_norm_plan(
    cur: Any | None,
    source_name: str,
    macros: Sequence[MacroDefinition],
    raw_columns: Sequence[str],
    syn: Any = None,
    rts: Mapping[str, float] | None = None,
    *,
    target_table: str | None = None,
    store: Any = None,
    check_cancelled: Callable[[], None] | None = None,
    corpus_sources: Sequence[str] | None = None,
    link_type: str | None = None,
) -> tuple[str, int | None]:
    if not raw_columns:
        raise ValueError("raw_columns must be provided")
    ei, pa_ops = escape_identifier, (_pyarrow_ops_for_cursor(cur) if cur is not None else frozenset[str]())
    ord_m = MacroCompiler.sort_macros_topologically(list(macros))
    nt_name = target_table or f"norm_{source_name}"
    raw_map, ovw_low, rts_ci = _norm_plan_maps(raw_columns, ord_m, rts)
    nt, sa = ei(nt_name), ei("src")
    src_from, has_row_eff = _source_from_clause(
        source_name, raw_columns, any(is_rare_token_idf_macro(m) for m in ord_m)
    )
    ddls, jns, drops, drv, c_main, d_by, syn_cache = (
        list[str](),
        list[str](),
        list[str](),
        dict[str, str](),
        dict[str, str](),
        dict[str, tuple[str, str]](),
        dict[str, dict[str, str]](),
    )
    resolved_upstream: list[MacroDefinition] = []
    try:
        for idx, raw_m in enumerate(ord_m):
            m = _resolve_macro_synonyms(raw_m, syn, syn_cache)
            ic_low, oc_low = m.input_column.lower(), m.output_column.lower()
            me, oce = c_main.get(ic_low, f"{sa}.{ei(raw_map.get(ic_low, m.input_column))}"), ei(m.output_column)
            ome = _plan_one_macro(
                cur,
                idx,
                m,
                me,
                src_from,
                sa,
                rts_ci.get(ic_low),
                pa_ops,
                ddls,
                jns,
                drops,
                d_by,
                check_cancelled=check_cancelled,
                corpus_sources=corpus_sources,
                upstream_macros=resolved_upstream,
                link_type=link_type,
            )
            resolved_upstream.append(m)
            drv[oc_low], c_main[oc_low] = f"    {ome} AS {oce}", ome
        select_sql = _build_norm_select_sql(
            source_name, raw_columns, ovw_low, jns, drv, src_from=src_from, has_row_override=has_row_eff
        )
        if cur is not None:
            return "", _exec_norm_plan(cur, source_name, select_sql, nt_name, store)
        return "\n\n".join([*ddls, f"CREATE OR REPLACE TABLE {nt} AS\n{select_sql};", *drops]), None
    finally:
        if cur is not None:
            for d in reversed(drops):
                with suppress(Exception):
                    cur.execute(d)


def materialize_table_macros(
    cur: Any,
    source_name: str,
    macros: Sequence[MacroDefinition],
    raw_columns: Sequence[str],
    syn: Any = None,
    rts: Mapping[str, float] | None = None,
    *,
    target_table: str | None = None,
    store: Any = None,
    check_cancelled: Callable[[], None] | None = None,
    corpus_sources: Sequence[str] | None = None,
    link_type: str | None = None,
) -> int | None:
    eff_link_type = link_type
    if eff_link_type is None and callable(read_cfg := getattr(store, "read_config", None)):
        cfg = read_cfg()
        if isinstance(cfg, Mapping):
            ts = _resolve_normalize_targets(source_name, cfg)
            eff_link_type = resolve_link_type(cfg, len(ts))
    return _run_norm_plan(
        cur,
        source_name,
        macros,
        raw_columns,
        syn,
        rts,
        target_table=target_table,
        store=store,
        check_cancelled=check_cancelled,
        corpus_sources=corpus_sources,
        link_type=eff_link_type,
    )[1]


def _eval_preview_pre_steps(
    c: Any, m_res: MacroDefinition, pre_steps: list[Any], sample_values: Sequence[str | None]
) -> list[str | None]:
    uniq = list(dict.fromkeys(sample_values))
    raw_tbl = pa.table({"__raw_val": pa.array([None if v is None else str(v) for v in uniq], type=pa.string())})
    plan, _ = _compile_pyarrow_plan(pre_steps, _pyarrow_ops_for_cursor(c))
    res_tbl = _eval_plan_on_chunk(c, plan, raw_tbl, mask_nulls=not _has_custom_sql_step(m_res))
    pre_map = dict(zip(uniq, res_tbl.column("__norm_val").to_pylist(), strict=True))
    return [None if (v := pre_map.get(iv)) is None else str(v) for iv in sample_values]


def _preview_rare_token_macro(
    c: Any, m_res: MacroDefinition, sample_values: Sequence[str | None], *, link_type: str | None = None
) -> MacroPreviewResponse:
    pre_steps, rt_step = validate_rare_token_idf_macro(m_res)
    pre_vals: Sequence[str | None] = (
        _eval_preview_pre_steps(c, m_res, pre_steps, sample_values) if pre_steps else sample_values
    )
    rt_outs = preview_rare_token_idf(c, pre_vals, rt_step.params, link_type=link_type)
    outs, rows = list[str | None](), list[MacroPreviewRow]()
    for iv, ov in zip(sample_values, rt_outs, strict=True):
        si = None if iv is None else str(iv)
        so = None if ov is None else ("[" + ", ".join(f"'{x}'" for x in ov) + "]")
        outs.append(so)
        rows.append(MacroPreviewRow(input_value=si, output_value=so))
    return MacroPreviewResponse(input_values=list(sample_values), output_values=outs, rows=rows)


def _preview_org_simhash_macro(
    c: Any, m_res: MacroDefinition, sample_values: Sequence[str | None]
) -> MacroPreviewResponse:
    enabled = [s for s in (m_res.steps or ()) if getattr(s, "enabled", True)]
    sig_step = next(s for s in enabled if normalize_step_type(s.type) == ORG_SIMHASH_STEP)
    pre_steps = [s for s in enabled if s is not sig_step]
    pre_vals: Sequence[str | None] = (
        _eval_preview_pre_steps(c, m_res, pre_steps, sample_values) if pre_steps else sample_values
    )
    res = preview_org_simhash(c, pre_vals, sig_step.params)
    rows = [
        MacroPreviewRow(input_value=None if iv is None else str(iv), output_value=ov)
        for iv, ov in zip(sample_values, res.output_values, strict=True)
    ]
    return MacroPreviewResponse(input_values=list(sample_values), output_values=res.output_values, rows=rows)


def preview_macro_transformations(
    macro: MacroDefinition, sample_values: Sequence[str | None], con: Any = None, **kw: Any
) -> MacroPreviewResponse:
    if not sample_values:
        return MacroPreviewResponse(input_values=[], output_values=[], rows=[])
    m_res = _resolve_macro_synonyms(macro, kw.get("synonym_store"), {})
    _validate_macro_steps(m_res)
    open_ephemeral = _pkg_attr("open_ephemeral_duckdb", open_ephemeral_duckdb)
    c = open_ephemeral() if con is None else con
    if con is None:
        register_phonetic_udfs(c)
        with suppress(Exception):
            register_sql_macros(c)
    try:
        if is_rare_token_idf_macro(m_res):
            return _preview_rare_token_macro(c, m_res, sample_values, link_type=kw.get("link_type"))
        if is_org_simhash_macro(m_res):
            return _preview_org_simhash_macro(c, m_res, sample_values)
        uniq = list(dict.fromkeys(sample_values))
        raw_tbl = pa.table({"__raw_val": pa.array([None if v is None else str(v) for v in uniq], type=pa.string())})
        enabled = [s for s in (m_res.steps or ()) if getattr(s, "enabled", True)]
        plan, _ = _compile_pyarrow_plan(enabled, _pyarrow_ops_for_cursor(c))
        res_tbl = _eval_plan_on_chunk(c, plan, raw_tbl, mask_nulls=not _has_custom_sql_step(m_res))
        mp = dict(zip(uniq, res_tbl.column("__norm_val").to_pylist(), strict=True))
        outs, rows = list[str | None](), list[MacroPreviewRow]()
        for iv in sample_values:
            ov, si = mp.get(iv), (None if iv is None else str(iv))
            fmt = "[" + ", ".join(f"'{x}'" for x in ov) + "]" if isinstance(ov, list) else str(ov)
            outs.append(so := (None if ov is None else fmt))
            rows.append(MacroPreviewRow(input_value=si, output_value=so))
        return MacroPreviewResponse(input_values=list(sample_values), output_values=outs, rows=rows)
    finally:
        if con is None:
            c.close()


def _cp(ctx: JobContext, s: str, src: str, out: str, c: int, t0: float, d: int, tot: int) -> None:
    ms = max(1, int((time.monotonic() - t0) * 1000))
    ctx.record_checkpoint(s, src, output_path=out, row_count=c, duration_ms=ms, status="done")
    ctx.report_progress(units_done=d, units_total=tot, **({"rows_out": c} if s == "materialize" else {}))


def _sample_distinct_ratios(cur: Any, ste: str, cols: list[str]) -> dict[str, float]:
    if not cols:
        return {}
    with suppress(Exception):
        aggs = ", ".join(f"approx_count_distinct({escape_identifier(c)})" for c in cols)
        row = cur.execute(f"SELECT COUNT(*), {aggs} FROM {ste}").fetchone()  # noqa: S608
        if row and (tot := int(row[0] or 0)) > 0:
            return {c: min(1.0, float(row[i + 1] or 0) / float(tot)) for i, c in enumerate(cols)}
    return {}


def _resolve_norm_inputs(
    cur: Any, src: str, ms: Sequence[MacroDefinition]
) -> tuple[list[str], list[MacroDefinition], dict[str, float]]:
    ste = escape_identifier(f"src_{src}")
    rcols = [str(d[0]) for d in cur.execute(f"DESCRIBE {ste}").fetchall()]
    raw_map = {c.lower(): c for c in rcols}
    av, eff, rts = set(raw_map), list[MacroDefinition](), dict[str, float]()
    for m in MacroCompiler.sort_macros_topologically(list(ms)):
        if m.input_column.lower() in av:
            eff.append(m)
            av.add(m.output_column.lower())
    with suppress(Exception):
        pq = f"SELECT column_name, distinct_count, total_count FROM {escape_identifier(f'profile_{src}')}"  # noqa: S608
        rts = {str(c): float(d) / float(t) for c, d, t in cur.execute(pq).fetchall() if int(t) > 0}
    if not rts and eff:
        raw_inputs = [
            rc for c in dict.fromkeys(m.input_column.lower() for m in eff) if (rc := raw_map.get(c)) is not None
        ]
        rts = _sample_distinct_ratios(cur, ste, raw_inputs)
    return rcols, eff, rts


def _exec_source_norm_sql(
    store: Any,
    cur: Any,
    src: str,
    eff: Sequence[MacroDefinition],
    rcols: Sequence[str],
    syn: Any = None,
    rts: Mapping[str, float] | None = None,
    *,
    check_cancelled: Callable[[], None] | None = None,
    corpus_sources: Sequence[str] | None = None,
    link_type: str | None = None,
) -> int:
    nt, nte = f"norm_{src}", escape_identifier(f"norm_{src}")
    if not _can_stream_norm_parquet(store):
        with suppress(Exception):
            cur.execute(f"DROP VIEW IF EXISTS {nte};")
    try:
        streamed_rows = materialize_table_macros(
            cur,
            src,
            eff,
            rcols,
            syn,
            rts,
            store=store,
            check_cancelled=check_cancelled,
            corpus_sources=corpus_sources,
            link_type=link_type,
        )
    except Exception:
        with suppress(Exception):
            cur.execute(f"DROP TABLE IF EXISTS {nte}; DROP VIEW IF EXISTS {nte};")
            qs = (
                "SELECT table_name FROM information_schema.tables "
                "WHERE starts_with(table_name, '__dict_') OR starts_with(table_name, '__rt_')"
            )
            for (tn,) in cur.execute(qs).fetchall():
                cur.execute(f"DROP TABLE IF EXISTS {escape_identifier(tn)};")
        raise
    if isinstance(streamed_rows, int):
        nc = streamed_rows
    else:
        nr = cur.execute(f"SELECT COUNT(*) FROM {nte}").fetchone()  # noqa: S608
        nc = int(nr[0]) if nr else 0
    if callable(upd := getattr(store, "update_table_count", None)):
        upd(nt, nc)
    invalidate_tf_cache(cur, None if getattr(store, "in_memory", False) else getattr(store, "cache_dir", None))
    return nc


def materialize_source_norm(
    store: Any,
    cur: Any,
    src: str,
    macros: Sequence[MacroDefinition],
    syn: Any = None,
    *,
    corpus_sources: Sequence[str] | None = None,
    link_type: str | None = None,
) -> int:
    rcols, eff, rts = _resolve_norm_inputs(cur, src, macros)
    eff_corpus, eff_link_type = corpus_sources, link_type
    if (eff_corpus is None or eff_link_type is None) and callable(read_cfg := getattr(store, "read_config", None)):
        cfg = read_cfg()
        if isinstance(cfg, Mapping):
            ts = _resolve_normalize_targets(src, cfg)
            resolved_lt = resolve_link_type(cfg, len(ts))
            if eff_link_type is None:
                eff_link_type = resolved_lt
            if eff_corpus is None and len(ts) > 1 and resolved_lt != "dedupe_only":
                avail = [s for s in ts if table_exists(cur, f"src_{s}")]
                eff_corpus = avail if len(avail) > 1 else None
    return _exec_source_norm_sql(
        store, cur, src, eff, rcols, syn, rts, corpus_sources=eff_corpus, link_type=eff_link_type
    )


def _norm_one(
    ctx: JobContext,
    cur: Any,
    src: str,
    ms: Any,
    syn: Any,
    b: int,
    tot: int,
    *,
    corpus_sources: Sequence[str] | None = None,
    link_type: str | None = None,
) -> int:
    t0, st, nt = time.monotonic(), f"src_{src}", f"norm_{src}"
    ste, nte = escape_identifier(st), escape_identifier(nt)
    try:
        r0 = cur.execute(f"SELECT COUNT(*) FROM {ste}").fetchone()  # noqa: S608
        ctx.store.update_table_count(st, cnt := (int(r0[0]) if r0 else 0))
    except Exception as e:
        raise RuntimeError(f"Failed to query source view/table '{st}': {e}") from e
    _cp(ctx, "init", src, "", cnt, t0, b + 1, tot)
    ctx.check_cancelled()
    t1 = time.monotonic()
    rcols, eff, rts = _resolve_norm_inputs(cur, src, ms)
    for m in eff:
        _validate_macro_steps(m)
    _cp(ctx, "compile", src, "", cnt, t1, b + 2, tot)
    ctx.check_cancelled()
    if ctx.is_checkpoint_done("materialize", src):
        with suppress(Exception):
            if (tc := cur.execute(f"SELECT count(*) FROM {nte}").fetchone()) is not None:  # noqa: S608
                ctx.store.update_table_count(nt, nc := int(tc[0]))
                ctx.report_progress(b + 3, tot, rows_out=nc)
                return nc
    t2 = time.monotonic()
    nc = _exec_source_norm_sql(
        ctx.store,
        cur,
        src,
        eff,
        rcols,
        syn,
        rts,
        check_cancelled=ctx.check_cancelled,
        corpus_sources=corpus_sources,
        link_type=link_type,
    )
    ctx.check_cancelled()
    _cp(ctx, "materialize", src, nt, nc, t2, b + 3, tot)
    return nc


def _resolve_normalize_targets(sn: Any, cfg: Mapping[str, Any]) -> list[str]:
    srcs = [s for s in (cfg.get("sources") or []) if isinstance(s, dict) and s.get("name")]
    ns = [str(s["name"]) for s in srcs]
    if not sn:
        if not ns:
            raise ValueError("No source_name provided")
        return ns
    sname = str(sn)
    if ns[1:] and resolve_link_type(cfg, len(ns)) != "dedupe_only" and sname in ns:
        return ns
    inc = [str(s["name"]) for s in srcs[1:] if s.get("incremental_delta")]
    if ns and inc and sname in {ns[0], *inc}:
        return [ns[0], *inc]
    return [sname]


def run_normalize_job(ctx: JobContext) -> None:
    ctx.check_cancelled()
    cfg = ctx.store.read_config()
    ts = _resolve_normalize_targets(ctx.params.get("source_name"), cfg)
    mr = (cfg.get("macros") or []) if (m0 := ctx.params.get("macros")) is None else m0
    ms = [MacroDefinition(**m) if isinstance(m, dict) else m for m in mr]
    tot = 3 * len(ts)
    rows = 0
    link_type = resolve_link_type(cfg, len(ts))
    corpus_sources = ts if (len(ts) > 1 and link_type != "dedupe_only") else None
    with ctx.get_duckdb_cursor() as cur:
        syn = SynonymStore(ctx.store)
        for i, s in enumerate(ts):
            rows += _norm_one(ctx, cur, s, ms, syn, i * 3, tot, corpus_sources=corpus_sources, link_type=link_type)
        with suppress(Exception):
            rsn = f"Normalized {', '.join(ts)} materialized ({rows} rows)"
            ctx.store.mark_stage_done("normalize", invalidate_downstream=True, reason=rsn)


def submit_normalize_job(job_manager: Any, store: Any, source_name: Any, macros: Any = None) -> str:
    p: dict[str, Any] = {} if source_name is None else {"source_name": source_name}
    if macros is not None:
        p["macros"] = [m.model_dump() for m in macros]
    jid = job_manager.submit_job(store=store, kind="normalize", params=p, runner=run_normalize_job)
    return str(jid)
