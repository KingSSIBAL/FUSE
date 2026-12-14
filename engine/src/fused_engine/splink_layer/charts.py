"""Splink Layer Vega-Lite Chart Normalization & Diagnostic Chart Builders."""

from __future__ import annotations

import contextlib
import re
import uuid
from typing import TYPE_CHECKING, Any, Literal, cast

import duckdb
import splink.exploratory as splink_exploratory
import sqlglot
from splink import ColumnExpression, DuckDBAPI
from sqlglot import exp

from fused_engine.sqlutil import (
    PROHIBITED_FILE_FUNC_PATTERN,
    derive_table_sample_seed,
    drop_rel,
    escape_identifier,
    open_ephemeral_duckdb,
    unquote_identifier,
    validate_where_clause,
)

from . import _compat as _c
from .predict import create_splink_linker
from .type_align import describe_cols_types, drop_temp_views, union_proj_exprs, widened_union_cols

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from splink import Linker

type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection

SPLINK_BLOCKING_ANALYSIS_LOCK = _c.SPLINK_BLOCKING_ANALYSIS_LOCK
_COLORS = {"red": "#D55E00", "green": "#0072B2", "black": "#e2e8f0", "grey": "#94a3b8", "gray": "#94a3b8"}
_EVAL_M = ["f1", "accuracy", "specificity", "npv"]


def normalize_splink_chart_spec(obj: Any) -> _Rec:
    if isinstance(obj, dict):
        spec = obj
    elif isinstance(cd := getattr(obj, "chart_dict", None), dict):
        spec = cd
    elif hasattr(obj, "to_dict"):
        spec = cast("_Rec", obj.to_dict())
    else:
        raise TypeError(f"Cannot convert {type(obj)} to dict")

    def _w(n: Any) -> Any:
        if isinstance(n, dict):
            return {
                k: (
                    _COLORS.get(v.lower(), v)
                    if k in ("color", "stroke", "fill", "value") and isinstance(v, str)
                    else (
                        [_COLORS.get(i.lower(), i) if isinstance(i, str) else _w(i) for i in v]
                        if k == "range" and isinstance(v, list)
                        else _w(v)
                    )
                )
                for k, v in n.items()
            }
        return [_w(i) for i in n] if isinstance(n, list) else n

    return cast("_Rec", _w(spec))


def chart_comparisons_from_records(records: Sequence[Mapping[str, Any]]) -> _Rec | None:
    """Render Splink's cumulative blocking comparisons chart from precomputed records without re-scanning DuckDB."""
    if not records:
        return None
    return normalize_splink_chart_spec(_c.CumulativeBlockingRuleComparisonsGeneratedChart(list(records)))


def generate_model_charts(linker: Linker) -> _Rec:
    return {
        k: normalize_splink_chart_spec(getattr(linker.visualisations, k)())
        for k in ("m_u_parameters_chart", "match_weights_chart", "parameter_estimate_comparisons_chart")
    }


def _add_chart_col(raw: str, seen: set[str], scalars: list[str]) -> None:
    if (c := raw.strip()) and c.lower() not in seen:
        seen.add(c.lower())
        scalars.append(c)


def _record_sql_chart_cols(sql_cond: str, seen: set[str], scalars: list[str], structs: dict[str, list[str]]) -> None:
    with contextlib.suppress(Exception):
        for cn in sqlglot.parse_one(sql_cond, read="duckdb").find_all(exp.Column):
            tn, nm = cn.table.strip(), cn.name.strip()
            if tn.lower().endswith(("_l", "_r")) and (base := tn[:-2].strip()) and nm:
                _add_chart_col(base, seen, scalars)
                flds = structs.setdefault(base.lower(), [])
                if nm.lower() not in {f.lower() for f in flds}:
                    flds.append(nm)
            elif not tn.lower().endswith(("_l", "_r")):
                _add_chart_col(nm[:-2] if nm.lower().endswith(("_l", "_r")) else nm, seen, scalars)


def _collect_chart_cols(settings_dict: _Rec, uc: str) -> tuple[list[str], dict[str, list[str]]]:
    seen, scalars, structs = {uc.lower()}, list[str](), dict[str, list[str]]()
    for c in (x for x in settings_dict.get("comparisons", ()) if isinstance(x, dict)):
        _add_chart_col(
            str(c.get("output_column_name") or c.get("column_name") or c.get("col_name") or ""), seen, scalars
        )
        for lv in c.get("comparison_levels", ()):
            if isinstance(lv, dict) and (sc := lv.get("sql_condition")):
                _record_sql_chart_cols(str(sc), seen, scalars, structs)
    for d in ("first_name", "surname", "dob") if not scalars else ():
        _add_chart_col(d, seen, scalars)
    return scalars, structs


def generate_charts_for_settings(settings_dict: _Rec, temp_dir: Any = None) -> _Rec:
    uc = str(settings_dict.get("unique_id_column_name") or "unique_id")
    scalars, structs = _collect_chart_cols(settings_dict, uc)
    cols = [
        f"{escape_identifier(uc)} INT",
        *(
            f"{escape_identifier(s)} STRUCT({sf})"
            if (sf := ", ".join(f"{escape_identifier(f)} VARCHAR" for f in structs.get(s.lower(), ())))
            else f"{escape_identifier(s)} VARCHAR"
            for s in scalars
        ),
    ]
    con = open_ephemeral_duckdb()
    try:
        vs = ", ".join(["1"] + ["NULL" if " STRUCT(" in c else "'a'" for c in cols[1:]])
        con.execute(f'CREATE TABLE "_dummy" ({", ".join(cols)}); INSERT INTO "_dummy" VALUES ({vs});')  # noqa: S608
        return generate_model_charts(
            create_splink_linker(con, "_dummy", settings_dict, temp_dir, validate_settings=False)
        )
    finally:
        con.close()


def generate_unlinkables_chart(
    linker: Linker, x_col: Literal["match_weight", "match_probability"] = "match_weight", **kw: Any
) -> _Rec:
    max_rows, seed, con = int(kw.get("max_rows", 50_000)), int(kw.get("seed", 42)), _c.get_linker_duckdb_con(linker)
    idfs, cnts = (getattr(linker, "_input_tables_dict", None) or {}), dict[str, int]()
    samp_tables: list[str] = []
    slnk = None
    before = _c.splink_table_names(linker)
    try:
        if con is not None:
            with contextlib.suppress(Exception):
                for nm, sdf in idfs.items():
                    cnts[nm] = int(
                        (
                            con.execute(f"SELECT COUNT(*) FROM {escape_identifier(sdf.physical_name)}").fetchone()  # noqa: S608
                            or (0,)
                        )[0]
                    )
        if (tot := sum(cnts.values())) > max_rows and con is not None:
            samp: dict[str, str] = {}
            for idx, (nm, sdf) in enumerate(sorted(idfs.items())):
                pq, ns = escape_identifier(sdf.physical_name), max(1, round(max_rows * cnts.get(nm, 0) / tot))
                csql = ", ".join(escape_identifier(str(r[0])) for r in con.execute(f"DESCRIBE {pq}").fetchall())
                tmp_tbl = f"_fuse_unlink_samp_{uuid.uuid4().hex}"
                t_seed = derive_table_sample_seed(seed, idx)
                con.execute(
                    f"CREATE TEMP TABLE {escape_identifier(tmp_tbl)} AS SELECT {csql} FROM {pq} USING SAMPLE reservoir({ns} ROWS) REPEATABLE ({t_seed})"  # noqa: S608
                )
                samp_tables.append(tmp_tbl)
                samp[nm] = tmp_tbl
            so = _c.get_settings_obj(linker)
            slnk = create_splink_linker(
                con,
                samp,
                dict(so.as_dict()) if so is not None and hasattr(so, "as_dict") else {},
                validate_settings=False,
            )
            return normalize_splink_chart_spec(slnk.evaluation.unlinkables_chart(x_col=x_col))
        return normalize_splink_chart_spec(linker.evaluation.unlinkables_chart(x_col=x_col))
    finally:
        if con is not None:
            for t in samp_tables:
                drop_rel(con, t)
            if slnk is not None:
                _c.drop_sdfs(*(getattr(slnk, "_input_tables_dict", None) or {}).values(), force=True)
            _c.drop_created_tables(con, linker, before)
            _c.drop_created_tables(con, slnk)


def generate_tf_adjustment_chart(linker: Linker, column: str, n_most_freq: int = 10, n_least_freq: int = 10) -> _Rec:
    return normalize_splink_chart_spec(
        linker.visualisations.tf_adjustment_chart(column, n_most_freq=n_most_freq, n_least_freq=n_least_freq)
    )


def build_splink_accuracy_chart_from_records(recs: list[_Rec], output_type: str) -> _Rec:
    if output_type in ("precision_recall", "roc"):
        return normalize_splink_chart_spec(
            (_c.PrecisionRecallChart if output_type == "precision_recall" else _c.ROCChart)(recs)
        )
    return normalize_splink_chart_spec(
        (_c.AccuracyChart if output_type == "accuracy" else _c.ThresholdSelectionToolChart)(recs, add_metrics=_EVAL_M)
    )


def _strip_internal_row_col(cols: list[tuple[str, str]]) -> list[tuple[str, str]]:
    filtered = [c for c in cols if c[0].lower() != "__row"]
    return filtered or cols


def _aligned_completeness_tables(raw: Any, table_names: Sequence[str], tok: str, temp_views: list[str]) -> list[str]:
    descs = [_strip_internal_row_col(describe_cols_types(raw, t)) for t in table_names]
    if len(table_names) == 1:
        if len(descs[0]) == len(describe_cols_types(raw, table_names[0])):
            return list(table_names)
        vn = f"_fuse_comp_v0_{tok}"
        cols_sql = ", ".join(escape_identifier(c) for c, _ in descs[0])
        raw.execute(
            f"CREATE TEMP VIEW {escape_identifier(vn)} AS SELECT {cols_sql} FROM {escape_identifier(table_names[0])}"  # noqa: S608
        )
        temp_views.append(vn)
        return [vn]
    keys = [f"t{i}" for i in range(len(table_names))]
    t_desc = dict(zip(keys, descs, strict=True))
    union_cols = widened_union_cols(raw, keys, t_desc, skip_col_low="source_dataset") or widened_union_cols(
        raw, keys, t_desc
    )
    aligned: list[str] = []
    for i, (k, tbl) in enumerate(zip(keys, table_names, strict=True)):
        vn = f"_fuse_comp_v{i}_{tok}"
        proj = ", ".join(union_proj_exprs(union_cols, t_desc[k]))
        raw.execute(f"CREATE TEMP VIEW {escape_identifier(vn)} AS SELECT {proj} FROM {escape_identifier(tbl)}")  # noqa: S608
        temp_views.append(vn)
        aligned.append(vn)
    return aligned


def generate_splink_completeness_chart(
    con: _Con, table_names: Sequence[str], display_names: Sequence[str] | None = None
) -> _Rec:
    if not table_names:
        raise ValueError("At least one table name is required for completeness chart.")
    raw, tok = getattr(con, "_raw", con), uuid.uuid4().hex[:8]
    raw_names = list(display_names) if display_names else list(table_names)
    if len(raw_names) != len(table_names):
        raise ValueError("display_names must match table_names length.")
    chart_names = [n.replace("'", "''") for n in raw_names]
    api = DuckDBAPI(connection=raw)
    temp_views: list[str] = []
    sdfs: list[Any] = []
    try:
        aligned_tables = _aligned_completeness_tables(raw, table_names, tok, temp_views)
        sdfs = [api.register(raw.table(t), table_name=f"_fuse_comp_{i}_{tok}") for i, t in enumerate(aligned_tables)]
        return normalize_splink_chart_spec(
            splink_exploratory.completeness_chart(sdfs, table_names_for_chart=chart_names)
        )
    finally:
        _c.drop_sdfs(*sdfs, force=True)
        _c.drop_created_tables(raw, api)
        drop_temp_views(raw, temp_views)


def _validate_scalar_col_ast(raw_col: str, col_map: Mapping[str, str]) -> ColumnExpression:
    if PROHIBITED_FILE_FUNC_PATTERN.search(raw_col):
        raise ValueError("Prohibited SQL function in column expression.")
    validate_where_clause(raw_col)
    ast = sqlglot.parse_one(raw_col, read="duckdb")
    if any(isinstance(n, (exp.Query, exp.AggFunc, exp.Window, exp.ByteString)) for n in ast.walk()):
        raise ValueError(
            "Profile column expression must be a scalar expression without subqueries, aggregates, windows, or escape strings."
        )
    cols = list(ast.find_all(exp.Column))
    if not cols or any(col.table or col.name.lower() not in col_map for col in cols):
        raise ValueError("Profile column expression must reference valid unqualified columns of the source table.")
    sql_expr = ast.sql(dialect="duckdb")
    if not re.search(r"\([^)]*\)", sql_expr) and "||" not in sql_expr:
        sql_expr = f"({sql_expr})"
    return ColumnExpression(sql_expr)


def _resolve_profile_column_expr(tbl_cols: Sequence[str], column: str) -> str | ColumnExpression:
    if not (raw_col := column.strip()):
        raise ValueError("Column or expression cannot be empty.")
    col_map = {c.lower(): c for c in tbl_cols}
    unquoted = unquote_identifier(raw_col)
    if (actual := col_map.get(raw_col.lower()) or col_map.get(unquoted.lower())) is not None:
        return escape_identifier(actual)
    return _validate_scalar_col_ast(raw_col, col_map)


def _profile_sample_cols(tbl_cols: Sequence[str], target_expr: str | ColumnExpression) -> list[str]:
    col_map = {c.lower(): c for c in tbl_cols}
    expr_sql = target_expr if isinstance(target_expr, str) else target_expr.raw_sql_expression
    with contextlib.suppress(Exception):
        ast = sqlglot.parse_one(expr_sql, read="duckdb")
        seen: set[str] = set()
        proj: list[str] = []
        for col in ast.find_all(exp.Column):
            if (actual := col_map.get(col.name.lower())) is not None and actual.lower() not in seen:
                seen.add(actual.lower())
                proj.append(actual)
        if proj:
            return proj
    return list(tbl_cols)


def generate_splink_profile_column_chart(
    con: _Con,
    table_name: str,
    column: str,
    *,
    seed: int = 42,
    max_rows: int = 100_000,
    top_n: int = 10,
    bottom_n: int = 10,
    row_count: int | None = None,
) -> _Rec:
    raw, tok = getattr(con, "_raw", con), uuid.uuid4().hex[:8]
    esc_tbl = escape_identifier(table_name)
    tbl_cols = [str(r[0]) for r in raw.execute(f"DESCRIBE {esc_tbl}").fetchall()]
    target_expr = _resolve_profile_column_expr(tbl_cols, column)
    total_rows = (
        int(row_count)
        if row_count is not None
        else int((raw.execute(f"SELECT COUNT(*) FROM {esc_tbl}").fetchone() or (0,))[0] or 0)  # noqa: S608
    )
    if total_rows <= 0:
        raise ValueError(f"Source table '{table_name}' is empty.")
    tmp_tbl: str | None = None
    src_tbl = table_name
    api = DuckDBAPI(connection=raw)
    sdf: Any = None
    try:
        if total_rows > max_rows:
            tmp_tbl = f"_fuse_prof_samp_{tok}"
            csql = ", ".join(escape_identifier(c) for c in _profile_sample_cols(tbl_cols, target_expr))
            raw.execute(
                f"CREATE TEMP TABLE {escape_identifier(tmp_tbl)} AS SELECT {csql} FROM {esc_tbl} USING SAMPLE reservoir({int(max_rows)} ROWS) REPEATABLE ({int(seed)})"  # noqa: S608
            )
            src_tbl = tmp_tbl
        sdf = api.register(raw.table(src_tbl), table_name=f"_fuse_prof_{tok}")
        return normalize_splink_chart_spec(
            splink_exploratory.profile_columns(sdf, column_expressions=[target_expr], top_n=top_n, bottom_n=bottom_n)
        )
    except _c.SplinkException as e:
        msg = str(e)
        if "No non-null column expressions" in msg:
            return {}
        summary = (
            msg.split("Error was:", 1)[1].split("\n\nLINE ", 1)[0].strip()
            if "Error was:" in msg
            else msg.splitlines()[0]
        )
        raise ValueError(summary or "Column expression evaluation failed.") from e
    finally:
        _c.drop_sdfs(sdf, force=True)
        _c.drop_created_tables(raw, api)
        if tmp_tbl is not None:
            drop_rel(raw, tmp_tbl)


def generate_splink_match_weights_histogram(con: _Con, scored_sql: str) -> _Rec:
    rs, mwh = scored_sql.strip(), f"_fused_mwh_pred_{uuid.uuid4().hex[:8]}"
    te, mq, sdf = escape_identifier(unquote_identifier(rs)), escape_identifier(mwh), None
    sq = rs if rs.lower().startswith(("select", "with")) else f"SELECT match_weight FROM {te}"  # noqa: S608
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {mq} AS WITH src AS ({sq}) "  # noqa: S608
        "SELECT TRY_CAST(match_weight AS DOUBLE) AS match_weight FROM src "
        "WHERE match_weight IS NOT NULL AND isfinite(TRY_CAST(match_weight AS DOUBLE))"
    )
    lnk = None
    try:
        if con.execute(f"SELECT 1 FROM {mq} LIMIT 1").fetchone() is None:  # noqa: S608
            raise ValueError("Scored pairs contain zero non-null match weights.")
        raw = getattr(con, "_raw", con)
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            lnk = create_splink_linker(
                con,
                {"_mwh": raw.sql("SELECT 1 AS unique_id_l")},
                {"link_type": "dedupe_only", "unique_id_column_name": "unique_id_l", "comparisons": []},
                temp_dir=None,
                validate_settings=False,
            )
            sdf = cast("_c.SplinkDataFrame", cast("Any", lnk)._table_to_splink_dataframe("__splink__df_predict", mwh))
            return normalize_splink_chart_spec(lnk.visualisations.match_weights_histogram(sdf))
    finally:
        _c.drop_sdfs(sdf)
        if lnk is not None:
            _c.drop_sdfs(*(getattr(lnk, "_input_tables_dict", None) or {}).values(), force=True)
        drop_rel(con, mwh)
        _c.drop_created_tables(con, lnk)
