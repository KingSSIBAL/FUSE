"""PyArrow-backed distinct-value normalization execution for NFKC, phone E.164, and phonetics."""

from __future__ import annotations

import unicodedata
import uuid
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine.normalize.compiler import (
    _NFKC_ZERO_WIDTH_RE,
    _PYARROW_ALWAYS_OPS,
    _PYARROW_BATCH_SIZE,
    _PYARROW_FALLBACK_OPS,
    MacroCompiler,
    _only_raw_val_col,
    _pkg_attr,
    is_array_step,
    normalize_step_type,
)
from fused_engine.schemas import MacroDefinition
from fused_engine.sqlutil import escape_identifier
from fused_engine.storage.store import _format_phone_e164, double_metaphone, soundex

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


def _apply_nfkc(val: Any) -> str | None:
    return None if val is None else _NFKC_ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", str(val))).strip()


def _apply_pyarrow_step(step_type: str, params: dict[str, Any], vals: list[Any]) -> pa.Array:
    if step_type == "nfkc":
        return pa.array([_apply_nfkc(v) for v in vals], type=pa.string())
    if step_type == "synonym_replace":
        return pa.array([None if v is None else unicodedata.normalize("NFKC", str(v)) for v in vals], type=pa.string())
    if step_type == "phone_e164":
        cc = str(params.get("country") or "")
        return pa.array([_format_phone_e164(None if v is None else str(v), cc) for v in vals], type=pa.string())
    if step_type == "soundex":
        return pa.array([soundex(None if v is None else str(v)) for v in vals], type=pa.string())
    strs = [None if v is None else str(v) for v in vals]
    if is_array_step("double_metaphone", params):
        return pa.array([double_metaphone(v) for v in strs], type=pa.list_(pa.string()))
    return pa.array([(dm[0] if (dm := double_metaphone(v)) else None) for v in strs], type=pa.string())


def _has_duckdb_fn(cur: Any, name: str) -> bool:
    with suppress(Exception):
        return (
            cur.execute("SELECT 1 FROM duckdb_functions() WHERE function_name = ? LIMIT 1", [name]).fetchone()
            is not None
        )
    return False


def _pyarrow_ops_for_cursor(cur: Any) -> frozenset[str]:
    missing = {op for op in _PYARROW_FALLBACK_OPS if not _has_duckdb_fn(cur, op)}
    if not _has_duckdb_fn(cur, "fuse_double_metaphone"):
        missing.add("double_metaphone")
    return _PYARROW_ALWAYS_OPS | missing


def _step_needs_pyarrow(s: Any, pa_ops: frozenset[str]) -> bool:
    if (nt := normalize_step_type(s.type)) not in pa_ops:
        return False
    return bool((s.params or {}).get("mapping")) if nt == "synonym_replace" else True


def _macro_needs_pyarrow(m: MacroDefinition, pa_ops: frozenset[str]) -> bool:
    return any(_step_needs_pyarrow(s, pa_ops) for s in (m.steps or ()) if getattr(s, "enabled", True))


def _compile_steps(expr: str, steps: list[Any]) -> tuple[str, str, bool]:
    cur, arr = expr, False
    for st in steps:
        cur, arr = MacroCompiler._compile_step(st.type, cur, st.params)
    return cur, ("VARCHAR[]" if arr else "VARCHAR"), arr


def _compile_pyarrow_plan(steps: list[Any], pa_ops: frozenset[str]) -> tuple[list[tuple[str, Any]], bool]:
    plan, sql_run, is_arr = list[tuple[str, Any]](), list[Any](), False
    for st in steps:
        if _step_needs_pyarrow(st, pa_ops):
            if sql_run:
                expr, cast_t, is_arr = _compile_steps('"__cur_val"', sql_run)
                plan.append(("sql", (expr, cast_t)))
                sql_run = []
            nt = normalize_step_type(st.type)
            plan.append(("py", (nt, dict(st.params or {}))))
            is_arr = is_array_step(nt, st.params)
            if nt == "synonym_replace":
                sql_run.append(st)
        else:
            sql_run.append(st)
    if sql_run or not steps:
        expr, cast_t, is_arr = _compile_steps('"__cur_val"', sql_run)
        plan.append(("sql", (expr, cast_t)))
    return plan, is_arr


def _eval_sql_run_arrow(cur: Any, tbl: pa.Table, expr: str, cast_t: str) -> pa.Table:
    reg = f"__fuse_pa_{uuid.uuid4().hex[:10]}"
    cur.register(reg, tbl)
    try:
        return cur.execute(
            f'SELECT "__raw_val", CAST({expr} AS {cast_t}) AS "__cur_val" FROM {escape_identifier(reg)}'  # noqa: S608
        ).to_arrow_table()
    finally:
        with suppress(Exception):
            cur.unregister(reg)


def _eval_plan_on_chunk(
    cur: Any, plan: Sequence[tuple[str, Any]], chunk_tbl: pa.Table, *, mask_nulls: bool
) -> pa.Table:
    raw_col = chunk_tbl.column("__raw_val")
    tbl = pa.table({"__raw_val": raw_col, "__cur_val": raw_col})
    for kind, payload in plan:
        if kind == "py":
            out_arr = _apply_pyarrow_step(payload[0], payload[1], tbl.column("__cur_val").to_pylist())
            tbl = pa.table({"__raw_val": raw_col, "__cur_val": out_arr})
        else:
            tbl = _eval_sql_run_arrow(cur, tbl, payload[0], payload[1])
    cur_col = tbl.column("__cur_val")
    if mask_nulls:
        import pyarrow.compute as pc

        norm_col = pc.if_else(pc.is_null(raw_col), pa.scalar(None, type=cur_col.type), cur_col)
    else:
        norm_col = cur_col
    return pa.table({"__raw_val": raw_col, "__norm_val": norm_col})


def _write_dict_chunk(cur: Any, dt: str, out_tbl: pa.Table, *, created: bool) -> None:
    reg = f"__fuse_dict_{uuid.uuid4().hex[:10]}"
    cur.register(reg, out_tbl)
    try:
        prefix = f"CREATE OR REPLACE TEMP TABLE {dt} AS" if not created else f"INSERT INTO {dt}"
        cur.execute(f'{prefix} SELECT "__raw_val", "__norm_val" FROM {escape_identifier(reg)};')  # noqa: S608
    finally:
        with suppress(Exception):
            cur.unregister(reg)


def _stream_pyarrow_dict(
    cur: Any,
    dt: str,
    sq_q: str,
    steps: list[Any],
    pa_ops: frozenset[str],
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> None:
    batch_size = int(_pkg_attr("_PYARROW_BATCH_SIZE", _PYARROW_BATCH_SIZE))
    plan, is_arr = _compile_pyarrow_plan(steps, pa_ops)
    mask_nulls = not any(normalize_step_type(s.type) == "custom_sql" for s in steps)
    dt_in = escape_identifier(f"__dict_in_{uuid.uuid4().hex[:10]}")
    cur.execute(f"CREATE OR REPLACE TEMP TABLE {dt_in} AS {sq_q};")
    try:
        bounds = cur.execute(f"SELECT MIN(rowid), MAX(rowid), COUNT(*) FROM {dt_in}").fetchone()  # noqa: S608
        if not bounds or int(bounds[2] or 0) == 0:
            out_t = "VARCHAR[]" if is_arr else "VARCHAR"
            cur.execute(
                f'CREATE OR REPLACE TEMP TABLE {dt} AS SELECT "__raw_val", CAST(NULL AS {out_t}) AS "__norm_val" FROM {dt_in} WHERE 1=0;'  # noqa: S608
            )
            return
        mn, mx, created = int(bounds[0]), int(bounds[1]), False
        for lo in range(mn, mx + 1, batch_size):
            if check_cancelled is not None:
                check_cancelled()
            chunk = cur.execute(
                f'SELECT "__raw_val" FROM {dt_in} WHERE rowid >= {lo} AND rowid < {lo + batch_size}'  # noqa: S608
            ).to_arrow_table()
            if chunk.num_rows:
                _write_dict_chunk(
                    cur, dt, _eval_plan_on_chunk(cur, plan, chunk, mask_nulls=mask_nulls), created=created
                )
                created = True
    finally:
        with suppress(Exception):
            cur.execute(f"DROP TABLE IF EXISTS {dt_in};")


def _is_sibling_custom_sql(st: Any) -> bool:
    if normalize_step_type(st.type) != "custom_sql":
        return False
    return not _only_raw_val_col(
        MacroDefinition(id="_sib", name="_sib", input_column="_c", output_column="_c", steps=[st])
    )


def _distinct_source_sql(
    ic: str, me: str, src_from: str, rv: str, jns: Sequence[str], d_by: Mapping[str, tuple[str, str]]
) -> str:
    if ic in d_by:
        return f"SELECT DISTINCT {d_by[ic][1]} AS {rv} FROM {d_by[ic][0]}"  # noqa: S608
    js = f"\n{'\n'.join(jns)}" if jns else ""
    return f"SELECT DISTINCT {me} AS {rv} FROM {src_from}{js}"  # noqa: S608


def _split_macro_segments(m: MacroDefinition) -> list[tuple[bool, list[Any]]]:
    segs, buf = list[tuple[bool, list[Any]]](), list[Any]()
    for st in (s for s in (m.steps or ()) if getattr(s, "enabled", True)):
        if _is_sibling_custom_sql(st):
            if buf:
                segs.append((False, buf))
                buf = []
            segs.append((True, [st]))
        else:
            buf.append(st)
    if buf:
        segs.append((False, buf))
    return segs


def _apply_pyarrow_macro(
    cur: Any,
    idx: int,
    m: MacroDefinition,
    me: str,
    src_from: str,
    pa_ops: frozenset[str],
    jns: list[str],
    drops: list[str],
    d_by: Mapping[str, tuple[str, str]],
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[str, tuple[str, str] | None]:
    ei = escape_identifier
    rv, nv = ei("__raw_val"), ei("__norm_val")
    cur_expr, cur_d_by = me, d_by.get(m.input_column.lower())
    for seg_i, (is_sib, steps) in enumerate(_split_macro_segments(m)):
        if is_sib:
            c, t, _ = _compile_steps(cur_expr, steps)
            cur_expr, cur_d_by = f"CAST({c} AS {t})", None
        elif any(_step_needs_pyarrow(s, pa_ops) for s in steps):
            dt = ei(f"__dict_{idx}_{seg_i}_{abs(hash(m.id)) % 100000}")
            sq_q = (
                f"SELECT DISTINCT {cur_d_by[1]} AS {rv} FROM {cur_d_by[0]}"  # noqa: S608
                if cur_d_by is not None
                else _distinct_source_sql("", cur_expr, src_from, rv, jns, {})
            )
            drops.append(f"DROP TABLE IF EXISTS {dt};")
            _stream_pyarrow_dict(cur, dt, sq_q, steps, pa_ops, check_cancelled=check_cancelled)
            jns.append(f"LEFT JOIN {dt} ON ({cur_expr}) IS NOT DISTINCT FROM {dt}.{rv}")
            cur_expr, cur_d_by = f"{dt}.{nv}", (dt, nv)
        else:
            c, t, _ = _compile_steps(cur_expr, steps)
            cur_expr = f"CAST({c} AS {t})"
            if cur_d_by is not None:
                dc, dt_t, _ = _compile_steps(cur_d_by[1], steps)
                cur_d_by = (cur_d_by[0], f"CAST({dc} AS {dt_t})")
    return cur_expr, cur_d_by
