"""Typed wide-scoring linker lifecycle, Arrow/DuckDB schema alignment, and model-column extraction."""

from __future__ import annotations

import contextlib
import re
import sys
import uuid
from typing import TYPE_CHECKING, Any

import duckdb
import pyarrow as pa
import sqlglot
from sqlglot import exp

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.tf import materialize_tf_tables, register_term_frequency_lookup, tf_table_name
from fused_engine.splink_layer.type_align import (
    _resolve_tbl,
    _widen_type,
    drop_temp_views,
    prepare_widened_multisource_views,
)
from fused_engine.sqlutil import (
    drop_rel,
    escape_identifier,
    normalize_link_mode,
    resolve_link_type,
    table_exists,
    unquote_identifier,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from splink import Linker

type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection

_SKIP_PFX = ("tf_", "gamma_", "bf_", "__row")
_FIXED_ARRAY_RE = re.compile(r"\[\d+\]$")
_SQL_SIDE_COL_RE = re.compile(r"\b([A-Za-z0-9_]+)_(?:l|r)\b")
_FIXED_ARRAY_FNS = frozenset(
    {
        "array_cosine_similarity",
        "array_cosine_distance",
        "array_distance",
        "array_inner_product",
        "array_negative_inner_product",
    }
)
_FIXED_ARRAY_FN_RE = re.compile(r"\b(?:" + "|".join(sorted(_FIXED_ARRAY_FNS)) + r")\s*\(", re.I)


def _pkg_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("fused_engine.splink_layer.slt_scoring")
    return getattr(pkg, name, default) if pkg is not None else default


def _register_wide_tf_lookups(
    con: _Con, lnk: Linker, tf_sources: Sequence[str] | None, temp_tf_tables: list[str]
) -> list[Any]:
    tf_sdfs: list[Any] = []
    seen: set[str] = set()
    for raw_col in _c.linker_tf_column_names(lnk):
        col = unquote_identifier(raw_col)
        if col in seen:
            continue
        seen.add(col)
        with contextlib.suppress(Exception):
            tf_tbl = tf_table_name(col)
            if table_exists(con, tf_tbl):
                tf_sdfs.append(register_term_frequency_lookup(lnk, con, tf_tbl, col))
            elif tf_sources:
                temp_tf_tables.append(tf_tbl)
                tf_sdfs.extend(
                    materialize_tf_tables(con, lnk, tf_sources, cache_dir=None, columns=[col], register=True)
                )
    return tf_sdfs


def _cleanup_wide_linker(
    con: _Con,
    lnk: Linker | None,
    tf_sdfs: Sequence[Any],
    temp_tf_tables: Sequence[str],
    temp_views: Sequence[str],
    dt: str | None,
) -> None:
    if lnk is not None:
        _c.drop_sdfs(*tf_sdfs, *(getattr(lnk, "_input_tables_dict", None) or {}).values(), force=True)
        _c.drop_created_tables(con, lnk)
    for t in temp_tf_tables:
        drop_rel(con, t)
    drop_temp_views(con, temp_views)
    if dt is not None:
        with contextlib.suppress(Exception):
            con.execute(f'DROP TABLE IF EXISTS "{dt}"')


def _resolve_wide_link_type(cfg: _Rec, tbls: Mapping[str, str], project_cfg: Mapping[str, Any] | None) -> str:
    rlt = normalize_link_mode(cfg.get("link_type"))
    rlt = "link_only" if rlt == "link" else ("dedupe_only" if rlt == "dedupe" else rlt)
    if len(tbls) >= 2 and rlt == "dedupe_only" and project_cfg:
        return resolve_link_type(project_cfg, len(tbls))
    return rlt


def _build_wide_inputs(
    con: _Con, cfg: _Rec, tbls: Mapping[str, str], project_cfg: Mapping[str, Any] | None, temp_views: list[str]
) -> tuple[dict[str, str], str, list[str]]:
    rlt = _resolve_wide_link_type(cfg, tbls, project_cfg)
    fa, ft = next(iter(tbls.items()))
    multi = len(tbls) >= 2 and rlt in ("link_only", "link_and_dedupe")
    if len(tbls) >= 2:
        uid_col = str(cfg.get("unique_id_column_name") or "unique_id")
        eff_pcfg = (
            {**(project_cfg or {}), "source_dataset_column_name": sc_col}
            if (sc_col := cfg.get("source_dataset_column_name"))
            and not (project_cfg or {}).get("source_dataset_column_name")
            else project_cfg
        )
        widened = prepare_widened_multisource_views(con, tbls, temp_views, cfg=eff_pcfg, uid_col=uid_col)
        tf_sources = [_resolve_tbl(con, t) for t in widened.values()]
        return (widened, rlt, tf_sources) if multi else ({fa: widened[fa]}, "dedupe_only", tf_sources)
    return {fa: ft}, "dedupe_only", [_resolve_tbl(con, ft)]


@contextlib.contextmanager
def _wide_linker(
    con: _Con,
    cfg: _Rec,
    td: Any,
    keys: Sequence[str],
    tbls: Mapping[str, str] | None = None,
    project_cfg: Mapping[str, Any] | None = None,
) -> Iterator[Linker]:
    wf = {"retain_matching_columns": True, "retain_intermediate_calculation_columns": True}
    lnk: Linker | None = None
    dt: str | None = None
    temp_views: list[str] = []
    temp_tf_tables: list[str] = []
    tf_sdfs: list[Any] = []
    tf_sources: list[str] | None = None
    mk_linker = _pkg_attr("create_splink_linker", create_splink_linker)
    try:
        if tbls:
            with contextlib.suppress(Exception):
                it, lt, tf_sources = _build_wide_inputs(con, cfg, tbls, project_cfg, temp_views)
                lnk = mk_linker(con, it, {**cfg, "link_type": lt, **wf}, td, validate_settings=False)
        if lnk is None:
            dt = f"_fuse_dummy_wide_{uuid.uuid4().hex[:8]}"
            cols = ", ".join(f"{escape_identifier(k)} VARCHAR" for k in keys) or "dummy_col VARCHAR"
            con.execute(f'CREATE OR REPLACE TEMP TABLE "{dt}" ({cols}); INSERT INTO "{dt}" DEFAULT VALUES;')
            lnk = mk_linker(con, {dt: dt}, {**cfg, "link_type": "dedupe_only", **wf}, td, validate_settings=False)
        tf_sdfs = _register_wide_tf_lookups(con, lnk, tf_sources, temp_tf_tables)
        yield lnk
    finally:
        _cleanup_wide_linker(con, lnk, tf_sdfs, temp_tf_tables, temp_views, dt)


def _real_linker_con(linker: Linker) -> _Con | None:
    raw = _c.get_linker_duckdb_con(linker)
    raw = getattr(raw, "_raw", raw)
    return raw if isinstance(raw, duckdb.DuckDBPyConnection) else None


def _linker_schema_types(linker: Linker, con: _Con) -> tuple[dict[str, str], dict[str, str]]:
    exact: dict[str, str] = {}
    lower: dict[str, str] = {}
    for alias, sdf in (getattr(linker, "_input_tables_dict", None) or {}).items():
        pn = getattr(sdf, "physical_name", None)
        names = (
            str(alias),
            str(pn or ""),
            str(getattr(sdf, "templated_name", "")),
            str(getattr(sdf, "dataset_display_name", "")),
        )
        if not isinstance(pn, str) or not pn or any(n.startswith("_fuse_dummy_wide_") for n in names):
            continue
        with contextlib.suppress(Exception):
            for col_name, col_type, *_ in con.execute(f"DESCRIBE {escape_identifier(pn)}").fetchall():
                cn, ct = str(col_name), str(col_type)
                if ct.upper() not in ("SQLNULL", "NULL", '"NULL"'):
                    exact.setdefault(cn, ct)
                    lower.setdefault(cn.lower(), ct)
    return exact, lower


def _is_numeric_list_field(field: pa.Field) -> bool:
    t = field.type
    if not (pa.types.is_list(t) or pa.types.is_large_list(t)):
        return False
    vt = t.value_type
    return bool(pa.types.is_floating(vt) or pa.types.is_integer(vt) or pa.types.is_decimal(vt))


def _cols_from_fixed_array_sql(sql_cond: str) -> set[str]:
    cols: set[str] = set()
    if not _FIXED_ARRAY_FN_RE.search(sql_cond):
        return cols
    with contextlib.suppress(Exception):
        ast = sqlglot.parse_one(sql_cond, read="duckdb")
        for fn in ast.find_all(exp.Func):
            fname = (fn.name if isinstance(fn, exp.Anonymous) else fn.sql_name()).lower()
            if fname in _FIXED_ARRAY_FNS:
                for c in fn.find_all(exp.Column):
                    cols.add(c.name[:-2] if not c.table and c.name.lower().endswith(("_l", "_r")) else c.name)
    return cols


def _fixed_array_cmp_cols(linker: Linker) -> set[str]:
    cols: set[str] = set()
    for cmp in getattr(_c.get_settings_obj(linker), "comparisons", None) or ():
        for lv in (
            cmp.get("comparison_levels") if isinstance(cmp, dict) else getattr(cmp, "comparison_levels", None)
        ) or ():
            sql_cond = lv.get("sql_condition") if isinstance(lv, dict) else getattr(lv, "sql_condition", None)
            if isinstance(sql_cond, str):
                cols.update(_cols_from_fixed_array_sql(sql_cond))
    return cols


def _infer_fixed_double_arrays(
    pa_l: pa.Table,
    pa_r: pa.Table,
    recs_l: list[_Rec],
    recs_r: list[_Rec],
    schema_types: tuple[dict[str, str], dict[str, str]],
    target_cols: set[str],
) -> dict[str, str]:
    if not target_cols:
        return {}
    exact, lower = schema_types
    target_lower = {c.lower() for c in target_cols}
    num_cols = {f.name for f in (*pa_l.schema, *pa_r.schema) if _is_numeric_list_field(f)}
    bad_cols = {
        f.name for f in (*pa_l.schema, *pa_r.schema) if not pa.types.is_null(f.type) and not _is_numeric_list_field(f)
    }
    inferred: dict[str, str] = {}
    for col in num_cols - bad_cols:
        if col not in target_cols and col.lower() not in target_lower:
            continue
        st_type = exact.get(col) or lower.get(col.lower())
        if st_type and _FIXED_ARRAY_RE.search(st_type.strip()):
            continue
        vals = [v for r in (*recs_l, *recs_r) if (v := r.get(col)) is not None]
        if vals and all(isinstance(v, (list, tuple)) for v in vals):
            lens = {len(v) for v in vals}
            if len(lens) == 1 and (n := next(iter(lens))) > 0:
                inferred[col] = f"DOUBLE[{n}]"
    return inferred


def _typed_rel(
    con: _Con,
    rel: duckdb.DuckDBPyRelation,
    null_cols: set[str],
    schema_types: tuple[dict[str, str], dict[str, str]],
    opp_types: dict[str, str],
    *,
    uid_col: str = "unique_id",
    fixed_arrays: dict[str, str] | None = None,
) -> duckdb.DuckDBPyRelation:
    exact, lower = schema_types
    fa = fixed_arrays or {}
    uid_low = uid_col.lower()
    exprs: list[str] = []
    for col, cur_type in zip(rel.columns, rel.types, strict=True):
        qc = escape_identifier(col)
        st_type = exact.get(col) or lower.get(col.lower())
        arr_type = fa.get(col)
        opp_type = opp_types.get(col)
        cur_s = str(cur_type)
        if col in null_cols:
            ctype = arr_type or st_type or opp_type or "VARCHAR"
            exprs.append(f"NULL::{ctype} AS {qc}")
        elif arr_type is not None:
            exprs.append(f"TRY_CAST({qc} AS {arr_type}) AS {qc}")
        elif st_type and (
            _FIXED_ARRAY_RE.search(st_type.strip())
            or (col.lower() != uid_low and st_type.strip().upper() != cur_s.strip().upper())
        ):
            exprs.append(f"TRY_CAST({qc} AS {st_type}) AS {qc}")
        elif (
            col.lower() != uid_low
            and st_type is None
            and opp_type
            and opp_type.strip().upper() != cur_s.strip().upper()
        ):
            wtype = _widen_type(con, cur_s, opp_type)
            exprs.append(f"TRY_CAST({qc} AS {wtype}) AS {qc}" if wtype.strip().upper() != cur_s.strip().upper() else qc)
        else:
            exprs.append(qc)
    return rel.project(", ".join(exprs)) if exprs else rel


def _score_typed_batch(
    linker: Linker, recs_l: list[_Rec], recs_r: list[_Rec], *, single: bool = False
) -> _c.SplinkDataFrame:
    if (con := _real_linker_con(linker)) is None:
        return (
            linker.inference.score_pair(recs_l[0], recs_r[0])
            if single
            else linker.inference.score_pairs(recs_l, recs_r)
        )
    pa_l, pa_r = pa.Table.from_pylist(recs_l), pa.Table.from_pylist(recs_r)
    rel_l, rel_r = con.from_arrow(pa_l), con.from_arrow(pa_r)
    null_l = {f.name for f in pa_l.schema if pa.types.is_null(f.type)} | {
        c for c, t in zip(rel_l.columns, rel_l.types, strict=True) if str(t).upper() in ("SQLNULL", "NULL")
    }
    null_r = {f.name for f in pa_r.schema if pa.types.is_null(f.type)} | {
        c for c, t in zip(rel_r.columns, rel_r.types, strict=True) if str(t).upper() in ("SQLNULL", "NULL")
    }
    types_l = {c: str(t) for c, t in zip(rel_l.columns, rel_l.types, strict=True) if c not in null_l}
    types_r = {c: str(t) for c, t in zip(rel_r.columns, rel_r.types, strict=True) if c not in null_r}
    st = _linker_schema_types(linker, con)
    fa = _infer_fixed_double_arrays(pa_l, pa_r, recs_l, recs_r, st, _fixed_array_cmp_cols(linker))
    uid_col = _c.linker_uid_and_src_cols(linker)[0]
    api: Any = linker._db_api
    sdf_l: _c.SplinkDataFrame | None = None
    sdf_r: _c.SplinkDataFrame | None = None
    try:
        sdf_l = api.register(
            _typed_rel(con, rel_l, null_l, st, types_r, uid_col=uid_col, fixed_arrays=fa),
            table_name=f"__splink__in_{uuid.uuid4().hex[:8]}",
        )
        sdf_r = api.register(
            _typed_rel(con, rel_r, null_r, st, types_l, uid_col=uid_col, fixed_arrays=fa),
            table_name=f"__splink__in_{uuid.uuid4().hex[:8]}",
        )
        return linker.inference.score_pair(sdf_l, sdf_r) if single else linker.inference.score_pairs(sdf_l, sdf_r)
    finally:
        _c.drop_sdfs(sdf_l, sdf_r, force=True, evict_linker=linker)


def _comp_as_dict_or_none(comp: Any) -> dict[str, Any] | None:
    if isinstance(comp, dict):
        return comp
    if callable(gc := getattr(comp, "get_comparison", None)):
        with contextlib.suppress(Exception):
            res = gc("duckdb").as_dict()
            return res if isinstance(res, dict) else None
    return None


def _extract_level_columns(lv: Any, mc: list[str]) -> None:
    if not isinstance(lv, dict):
        return
    if isinstance(tfc := lv.get("tf_adjustment_column"), str) and tfc and tfc not in mc:
        mc.append(tfc)
    for m in _SQL_SIDE_COL_RE.findall(str(lv.get("sql_condition") or "")):
        if m not in mc and not m.startswith(_SKIP_PFX[:3]):
            mc.append(m)


def _extract_model_columns(nset: _Rec) -> list[str]:
    mc: list[str] = []
    for raw_comp in nset.get("comparisons") or ():
        if (comp := _comp_as_dict_or_none(raw_comp)) is None:
            continue
        cn = comp.get("output_column_name") or comp.get("column_name")
        if isinstance(cn, str) and cn and cn not in mc:
            mc.append(cn)
        for lv in comp.get("comparison_levels") or ():
            _extract_level_columns(lv, mc)
    return mc
