"""On-demand wide scoring, waterfall chart generation, and SLT clerical labelling tool rendering."""

from __future__ import annotations

import contextlib
import html
import logging
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import duckdb
import pyarrow as pa
import sqlglot
from sqlglot import exp

from fused_engine.sqlutil import canonical_source_name, drop_rel, escape_identifier, normalize_link_mode, resolve_link_type, resolve_resources_dir, resolve_unique_id_col, table_exists, unquote_identifier

from . import _compat as _c
from .predict import create_splink_linker
from .tf import materialize_tf_tables, register_term_frequency_lookup, tf_table_name

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    from splink import Linker

type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection
logger = logging.getLogger(__name__)
_SKIP_PFX = ("tf_", "gamma_", "bf_", "__row")
_FIXED_ARRAY_RE = re.compile(r"\[\d+\]$")
_ARRAY_DIMS_RE = re.compile(r"(?:\[\d*\])+$")
_ARRAY_TOK_RE = re.compile(r"\[\d*\]")
_FIXED_ARRAY_FNS = frozenset({"array_cosine_similarity", "array_cosine_distance", "array_distance", "array_inner_product", "array_negative_inner_product"})
_FIXED_ARRAY_FN_RE = re.compile(r"\b(?:" + "|".join(sorted(_FIXED_ARRAY_FNS)) + r")\s*\(", re.I)
_FUSE_SLT_CSS = (
    '<style id="fuse-slt-dark-theme">'
    ":root{--fuse-bg:#020617;--fuse-surface:#0F172A;--fuse-surface-alt:#1E293B;--fuse-border:#1E293B;"
    "--fuse-border-strong:#334155;--fuse-text:#F8FAFC;--fuse-text-muted:#94A3B8;--fuse-null:#64748B;"
    "--fuse-banner-bg:#0F172A;--fuse-banner-fg:#38BDF8;--fuse-focal-bg:#172554;--fuse-focal-border:#2563EB;"
    "--fuse-pred-bg:#134E4A;--fuse-pred-fg:#99F6E4;--fuse-exact-bg:rgba(13,148,136,0.22);--fuse-exact-fg:#CCFBF1;"
    "--fuse-fuzzy-bg:rgba(245,158,11,0.20);--fuse-fuzzy-fg:#FDE68A;--fuse-mismatch-bg:rgba(213,94,0,0.20);"
    "--fuse-mismatch-fg:#FED7AA}"
    "html.fuse-light,body.fuse-light{--fuse-bg:#F8FAFC;--fuse-surface:#FFFFFF;--fuse-surface-alt:#F1F5F9;"
    "--fuse-border:#E2E8F0;--fuse-border-strong:#CBD5E1;--fuse-text:#0F172A;--fuse-text-muted:#475569;"
    "--fuse-null:#64748B;--fuse-banner-bg:#F0FDFA;--fuse-banner-fg:#0F766E;--fuse-focal-bg:#EFF6FF;"
    "--fuse-focal-border:#2563EB;--fuse-pred-bg:#F0FDFA;--fuse-pred-fg:#0F766E;--fuse-exact-bg:#CCFBF1;"
    "--fuse-exact-fg:#115E59;--fuse-fuzzy-bg:#FEF3C7;--fuse-fuzzy-fg:#92400E;--fuse-mismatch-bg:#FFEDD5;"
    "--fuse-mismatch-fg:#9A3412}"
    "html,body{background-color:var(--fuse-bg)!important;color:var(--fuse-text)!important;padding:8px 12px!important;"
    'margin:0!important;overflow-x:hidden!important;overflow-y:auto!important;box-sizing:border-box!important;font-family:"Inter",system-ui,-apple-system,sans-serif!important}'
    "#slt-blind-banner{padding:6px 12px!important;margin-bottom:6px!important;border-radius:6px!important;"
    "background:var(--fuse-banner-bg)!important;border:1px solid var(--fuse-border)!important;color:var(--fuse-banner-fg)!important;font-size:12px!important}"
    "#outer_container,#observablehq-table-interface,#observablehq-table-interface>div{width:100%!important;max-width:100%!important;overflow:visible!important;box-sizing:border-box!important}"
    "h1,#observablehq-beta_header,#observablehq-blurb,#observablehq-existing_labels_csv,#observablehq-dl,#copy_labels_textarea,#beta-notice,#observablehq-checkboxes,#observablehq-show_splink_predictions_in_interface,#main-interface-table tr:first-child,.table_header.user_input_column,.col_clerical_match_score,.col_notes_input,.fuse-col-hidden{display:none!important}"
    "table#main-interface-table{width:100%!important;max-width:100%!important;table-layout:fixed!important;box-sizing:border-box!important;background-color:var(--fuse-surface)!important;color:var(--fuse-text)!important;border:1px solid var(--fuse-border)!important;border-radius:8px!important;overflow:hidden!important;font-size:13px!important;margin-bottom:0!important}"
    "#main-interface-table th,#main-interface-table td{padding:8px 10px!important;border-color:var(--fuse-border)!important;color:var(--fuse-text)!important;max-width:none!important;overflow-wrap:anywhere!important;word-break:break-word!important;white-space:normal!important}"
    "#main-interface-table td p{margin:0!important;color:inherit!important}"
    "#main-interface-table .table_header{border-bottom:1px solid var(--fuse-border-strong)!important;color:var(--fuse-text)!important}"
    ".table_header.splink_predictions_column{background-color:var(--fuse-pred-bg)!important;color:var(--fuse-pred-fg)!important}"
    ".table_header.source_data_column{background-color:var(--fuse-surface-alt)!important;color:var(--fuse-text-muted)!important;text-transform:uppercase!important;font-size:11px!important;letter-spacing:0.04em!important}"
    "#main-interface-table tr.original_record_row td.original_record_cell{background-color:var(--fuse-focal-bg)!important;color:var(--fuse-text)!important;font-weight:600!important;border-bottom:2px solid var(--fuse-focal-border)!important}"
    "#main-interface-table tr.potential_matches_spacer_row td{background-color:var(--fuse-bg)!important;color:var(--fuse-text-muted)!important;font-size:11px!important;font-weight:600!important;text-transform:uppercase!important;letter-spacing:0.05em!important;padding:6px 10px!important}"
    "#main-interface-table tr.potential_match_table_row td{background-color:var(--fuse-surface)!important;color:var(--fuse-text)!important;font-weight:500!important}"
    "#main-interface-table tr.potential_match_table_row td.fuse-cell-exact{background-color:var(--fuse-exact-bg)!important;color:var(--fuse-exact-fg)!important;font-weight:600!important}"
    "#main-interface-table tr.potential_match_table_row td.fuse-cell-fuzzy{background-color:var(--fuse-fuzzy-bg)!important;color:var(--fuse-fuzzy-fg)!important;font-weight:600!important}"
    "#main-interface-table tr.potential_match_table_row td.fuse-cell-mismatch{background-color:var(--fuse-mismatch-bg)!important;color:var(--fuse-mismatch-fg)!important;font-weight:500!important}"
    '.fuse-null-glyph{color:var(--fuse-null)!important;font-family:"JetBrains Mono",monospace!important;font-weight:400!important;opacity:0.85;user-select:none}'
    "body.scores-hidden .splink_predictions_column,body.scores-hidden .col_match_weight,body.scores-hidden .col_match_probability,body.scores-hidden .col_model_truth_status{display:none!important}"
    ".d3-tooltip{background:var(--fuse-surface)!important;color:var(--fuse-text)!important;border:1px solid var(--fuse-border-strong)!important;padding:8px 10px!important;border-radius:6px!important;box-shadow:0 10px 15px -3px rgba(0,0,0,0.35)!important;font-size:12px!important}"
    "</style>"
)
_GF1 = r"<link[^>]+fonts\.g(?:oogleapis|static)\.com[^>]*>"
_GF2 = r"@import\s+url\([^)]*fonts\.g(?:oogleapis|static)\.com[^)]*\);?"


def _resolve_tbl(con: _Con, ref: str) -> str:
    for cand in (ref, f"src_{ref[5:]}") if ref.startswith("norm_") else (ref,):
        with contextlib.suppress(Exception):
            con.execute(f"DESCRIBE {escape_identifier(cand)}")
            return cand
    return ref


_TYPE_FAMILIES: dict[str, str] = {
    **dict.fromkeys(
        (
            "TINYINT",
            "SMALLINT",
            "INTEGER",
            "INT",
            "INT1",
            "INT2",
            "INT4",
            "INT8",
            "BIGINT",
            "HUGEINT",
            "INT128",
            "UTINYINT",
            "USMALLINT",
            "UINTEGER",
            "UBIGINT",
            "UHUGEINT",
            "UINT128",
            "FLOAT",
            "FLOAT4",
            "REAL",
            "DOUBLE",
            "FLOAT8",
            "DOUBLE PRECISION",
            "DECIMAL",
            "NUMERIC",
            "DEC",
            "VARINT",
            "BIGNUM",
        ),
        "numeric",
    ),
    **dict.fromkeys(("DATE", "DATETIME", "TIMESTAMP", "TIMESTAMPTZ", "TIMESTAMP_TZ", "TIMESTAMP WITH TIME ZONE", "TIMESTAMP WITHOUT TIME ZONE", "TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS", "TIMESTAMP_SEC", "TIMESTAMP_US"), "datetime"),
    **dict.fromkeys(("TIME", "TIMETZ", "TIME_TZ", "TIME WITH TIME ZONE", "TIME WITHOUT TIME ZONE"), "time"),
    "INTERVAL": "interval",
    **dict.fromkeys(("BOOL", "BOOLEAN"), "boolean"),
    "UUID": "uuid",
    **dict.fromkeys(("BLOB", "BYTEA", "BINARY", "VARBINARY"), "blob"),
    **dict.fromkeys(("BIT", "BITSTRING"), "bit"),
    **dict.fromkeys(("VARCHAR", "TEXT", "STRING", "CHAR", "BPCHAR", "CHARACTER VARYING", "NVARCHAR", "ENUM"), "string"),
    "STRUCT": "struct",
    "MAP": "map",
    "UNION": "union",
}


_NULL_TYPES = frozenset({"SQLNULL", "NULL", '"NULL"'})
_LIST_DTYPES = frozenset({exp.DataType.Type.ARRAY, exp.DataType.Type.LIST})


def _type_family(base_type: str) -> str:
    head = base_type.split("(", 1)[0].strip().upper()
    return _TYPE_FAMILIES.get(head, head)


def _split_array_type(ctype: str) -> tuple[str, str]:
    s = ctype.strip()
    if m := _ARRAY_DIMS_RE.search(s):
        return s[: m.start()].strip(), m.group(0)
    return s, ""


def _sanitize_null_type(ctype: str) -> str:
    base, sfx = _split_array_type(ctype)
    return f"VARCHAR{sfx}" if base.upper() in _NULL_TYPES else ctype.strip()


def _array_dim_suffix(sfx1: str, sfx2: str) -> str | None:
    if not sfx1 and not sfx2:
        return ""
    if not sfx1 or not sfx2:
        return None
    d1, d2 = _ARRAY_TOK_RE.findall(sfx1), _ARRAY_TOK_RE.findall(sfx2)
    if len(d1) != len(d2):
        return None
    return "".join(a if a == b else "[]" for a, b in zip(d1, d2, strict=True))


def _parse_dtype(type_str: str) -> exp.DataType | None:
    with contextlib.suppress(Exception):
        return exp.DataType.build(type_str, dialect="duckdb")
    return None


def _canonical_typeof(con: _Con, type_str: str) -> str | None:
    with contextlib.suppress(Exception):
        if row := con.execute(f"SELECT typeof(NULL::{type_str})").fetchone():
            return str(row[0])
    return None


def _struct_fields(dt: exp.DataType) -> dict[str, exp.DataType] | None:
    fields: dict[str, exp.DataType] = {}
    for col in dt.expressions:
        if not isinstance(col, exp.ColumnDef) or not isinstance(col.kind, exp.DataType) or not col.name:
            return None
        fields[col.name.lower()] = col.kind
    return fields


def _children_compatible(con: _Con, e1: Sequence[exp.Expression], e2: Sequence[exp.Expression], n: int) -> bool:
    if len(e1) != n or len(e2) != n:
        return False
    return all(isinstance(a, exp.DataType) and isinstance(b, exp.DataType) and _dt_compatible(con, a, b) for a, b in zip(e1, e2, strict=True))


def _dt_compatible(con: _Con, dt1: exp.DataType, dt2: exp.DataType) -> bool:  # noqa: C901  # ponytail: split when next touched
    t1, t2 = dt1.this, dt2.this
    if exp.DataType.Type.NULL in (t1, t2):
        return True
    if t1 in _LIST_DTYPES or t2 in _LIST_DTYPES:
        if t1 not in _LIST_DTYPES or t2 not in _LIST_DTYPES or (dt1.args.get("values") or []) != (dt2.args.get("values") or []):
            return False
        return _children_compatible(con, dt1.expressions, dt2.expressions, 1)
    if t1 == exp.DataType.Type.MAP or t2 == exp.DataType.Type.MAP:
        return t1 == t2 and _children_compatible(con, dt1.expressions, dt2.expressions, 2)
    if t1 == exp.DataType.Type.STRUCT or t2 == exp.DataType.Type.STRUCT:
        if t1 != t2 or (f1 := _struct_fields(dt1)) is None or (f2 := _struct_fields(dt2)) is None:
            return False
        return all(_dt_compatible(con, f1[k], f2[k]) for k in f1.keys() & f2.keys())
    if t1 == exp.DataType.Type.UNION or t2 == exp.DataType.Type.UNION:
        if t1 != t2:
            return False
        c1 = _canonical_typeof(con, dt1.sql(dialect="duckdb"))
        return c1 is not None and c1 == _canonical_typeof(con, dt2.sql(dialect="duckdb"))
    return _type_family(dt1.sql(dialect="duckdb")) == _type_family(dt2.sql(dialect="duckdb"))


def _bases_compatible(con: _Con, b1: str, b2: str) -> bool:
    if (dt1 := _parse_dtype(b1)) is not None and (dt2 := _parse_dtype(b2)) is not None:
        return _dt_compatible(con, dt1, dt2)
    return _type_family(b1) == _type_family(b2)


def widen_type(con: _Con, t1: str, t2: str) -> str:
    """Widen two DuckDB SQL types across multi-source columns, preserving matching array dimensions."""
    s1, s2 = t1.strip(), t2.strip()
    u1, u2 = s1.upper(), s2.upper()
    if u1 in _NULL_TYPES:
        return _sanitize_null_type(s2)
    if u2 in _NULL_TYPES or u1 == u2:
        return _sanitize_null_type(t1)
    b1, sfx1 = _split_array_type(s1)
    b2, sfx2 = _split_array_type(s2)
    if (sfx := _array_dim_suffix(sfx1, sfx2)) is None:
        return "VARCHAR"
    nb1, nb2 = b1.upper() in _NULL_TYPES, b2.upper() in _NULL_TYPES
    if nb1 or nb2:
        return f"VARCHAR{sfx}" if nb1 and nb2 else f"{b2 if nb1 else b1}{sfx}"
    if not _bases_compatible(con, b1, b2):
        return "VARCHAR"
    if _type_family(b1) == "union":
        canon = _canonical_typeof(con, b1)
        return f"{canon}{sfx}" if canon is not None and canon == _canonical_typeof(con, b2) else "VARCHAR"
    q1, q2 = f"{b1}{sfx}", f"{b2}{sfx}"
    with contextlib.suppress(Exception):
        if row := con.execute(f"SELECT typeof(u) FROM (SELECT NULL::{q1} AS u UNION ALL SELECT NULL::{q2} AS u) LIMIT 1").fetchone():
            return str(row[0])
    return "VARCHAR"


_widen_type = widen_type


def widened_union_cols(con: _Con, keys: Sequence[str], t_desc: Mapping[str, Sequence[tuple[str, str]]], *, skip_col_low: str | frozenset[str] | set[str] | None = None) -> dict[str, tuple[str, str]]:
    """Compute case-insensitive union of columns with widened DuckDB types across sources."""
    skip_set = {skip_col_low} if isinstance(skip_col_low, str) else (skip_col_low or frozenset())
    union_cols: dict[str, tuple[str, str]] = {}
    for k in keys:
        for cname, ctype in t_desc[k]:
            clow = cname.lower()
            if clow in skip_set:
                continue
            if clow not in union_cols:
                union_cols[clow] = (cname, ctype)
            else:
                prev_name, prev_type = union_cols[clow]
                if prev_type.strip().upper() != ctype.strip().upper():
                    union_cols[clow] = (prev_name, widen_type(con, prev_type, ctype))
    return union_cols


def union_proj_exprs(union_cols: Mapping[str, tuple[str, str]], cols_types: Sequence[tuple[str, str]], *, col_override: tuple[str, str, str] | None = None) -> list[str]:
    """Build SQL projection expressions aligning a source's columns and types to union_cols."""
    tmap = {cname.lower(): (cname, ctype) for cname, ctype in cols_types}
    if col_override is not None:
        tmap[col_override[0]] = (col_override[1], col_override[2])
    exprs: list[str] = []
    for clow, (cname, ctype) in union_cols.items():
        safe_ct = _sanitize_null_type(ctype)
        qc = escape_identifier(cname)
        if clow in tmap:
            src_name, src_type = tmap[clow]
            qsrc = escape_identifier(src_name)
            if src_type.strip().upper() != safe_ct.strip().upper():
                exprs.append(f"TRY_CAST({qsrc} AS {safe_ct}) AS {qc}")
            elif src_name != cname:
                exprs.append(f"{qsrc} AS {qc}")
            else:
                exprs.append(qsrc)
        else:
            exprs.append(f"NULL::{safe_ct} AS {qc}")
    return exprs


def drop_temp_views(con: _Con | None, temp_views: Sequence[str]) -> None:
    """Drop temporary DuckDB views created for multi-source schema alignment."""
    if con is None or not temp_views:
        return
    for vn in temp_views:
        with contextlib.suppress(Exception):
            con.execute(f"DROP VIEW IF EXISTS {escape_identifier(vn)}")


def _widened_uid_overrides(con: _Con, resolved: Mapping[str, str], t_desc: Mapping[str, Sequence[tuple[str, str]]], cfg: Mapping[str, Any] | None, uid_col: str | None) -> tuple[dict[str, tuple[str, str]], str | None]:
    if cfg is None or not uid_col:
        return {}, None
    uid_low = uid_col.lower()
    cols_map = {k: {cn.lower(): (cn, ct) for cn, ct in t_desc[k]} for k in resolved}
    cfg_src_uids = {str(u).strip().lower() for s in (cfg.get("sources") or ()) if isinstance(s, Mapping) and isinstance(u := s.get("unique_id_col"), str) and u.strip()}
    if uid_low not in cfg_src_uids and all(uid_low in cm for cm in cols_map.values()):
        return {}, None
    src_pks = {k: cols_map[k][su_l] for k, act in resolved.items() if (su_l := resolve_unique_id_col(con, act, cfg=cfg, source_name=k).lower()) in cols_map[k]}
    if not src_pks or not any(pk.lower() != uid_low for pk, _ in src_pks.values()):
        return {}, None
    pk_types = [ct for _, ct in src_pks.values()]
    pk_type = pk_types[0]
    for ct in pk_types[1:]:
        if pk_type.strip().upper() != ct.strip().upper():
            pk_type = widen_type(con, pk_type, ct)
    return {k: pk for k, pk in src_pks.items() if pk[0].lower() != uid_low}, pk_type


def prepare_widened_multisource_views(con: _Con, input_tables: Mapping[str, str] | Sequence[str], temp_views: list[str], *, cfg: Mapping[str, Any] | None = None, uid_col: str | None = None) -> dict[str, str]:
    """Create widened TEMP VIEWs for multi-source tables when schemas differ, preserving alias keys."""
    it_map = dict(input_tables) if isinstance(input_tables, Mapping) else {t: t for t in input_tables}
    if len(it_map) < 2:
        return it_map
    resolved = {k: _resolve_tbl(con, v) for k, v in it_map.items()}
    t_desc: dict[str, list[tuple[str, str]]] = {}
    for k, act in resolved.items():
        try:
            t_desc[k] = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {escape_identifier(act)}").fetchall()]
        except Exception:
            return it_map
    overrides, pk_type = _widened_uid_overrides(con, resolved, t_desc, cfg, uid_col)
    src_col_low = str((cfg or {}).get("source_dataset_column_name") or "source_dataset").lower()
    skip_src = frozenset({src_col_low, "source_dataset"})
    has_src_col = any(c.lower() in skip_src for cs in t_desc.values() for c, _ in cs)
    if not overrides and not has_src_col and len({frozenset((c.lower(), ct.upper()) for c, ct in cs) for cs in t_desc.values()}) <= 1:
        return it_map
    union_cols = widened_union_cols(con, list(it_map), t_desc, skip_col_low=skip_src) or widened_union_cols(con, list(it_map), t_desc)
    if overrides and uid_col and pk_type is not None:
        uid_low = uid_col.lower()
        union_cols[uid_low] = (union_cols[uid_low][0] if uid_low in union_cols else uid_col, pk_type)
    tok = uuid.uuid4().hex[:8]
    out: dict[str, str] = {}
    created_by_act: dict[tuple[str, tuple[str, str, str] | None], str] = {}
    for i, (k, act) in enumerate(resolved.items()):
        ovr = (uid_col.lower(), *overrides[k]) if (uid_col and k in overrides) else None
        cache_key = (act, ovr)
        if cache_key in created_by_act:
            out[k] = created_by_act[cache_key]
            continue
        exprs = union_proj_exprs(union_cols, t_desc[k], col_override=ovr)
        vn = f"_fuse_wide_v_{i}_{tok}"
        con.execute(f"CREATE OR REPLACE TEMP VIEW {escape_identifier(vn)} AS SELECT {', '.join(exprs)} FROM {escape_identifier(act)}")
        temp_views.append(vn)
        created_by_act[cache_key] = vn
        out[k] = vn
    return out


def _register_wide_tf_lookups(con: _Con, lnk: Linker, tf_sources: Sequence[str] | None, temp_tf_tables: list[str]) -> list[Any]:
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
                tf_sdfs.extend(materialize_tf_tables(con, lnk, tf_sources, cache_dir=None, columns=[col], register=True))
    return tf_sdfs


def _cleanup_wide_linker(con: _Con, lnk: Linker | None, tf_sdfs: Sequence[Any], temp_tf_tables: Sequence[str], temp_views: Sequence[str], dt: str | None) -> None:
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


@contextlib.contextmanager
def _wide_linker(con: _Con, cfg: _Rec, td: Any, keys: Sequence[str], tbls: Mapping[str, str] | None = None, project_cfg: Mapping[str, Any] | None = None) -> Iterator[Linker]:
    wf = {"retain_matching_columns": True, "retain_intermediate_calculation_columns": True}
    lnk: Linker | None = None
    dt: str | None = None
    temp_views: list[str] = []
    temp_tf_tables: list[str] = []
    tf_sdfs: list[Any] = []
    tf_sources: list[str] | None = None
    try:
        if tbls:
            rlt = _resolve_wide_link_type(cfg, tbls, project_cfg)
            fa, ft = next(iter(tbls.items()))
            multi = len(tbls) >= 2 and rlt in ("link_only", "link_and_dedupe")
            with contextlib.suppress(Exception):
                if multi:
                    uid_col = str(cfg.get("unique_id_column_name") or "unique_id")
                    eff_pcfg = {**(project_cfg or {}), "source_dataset_column_name": sc_col} if (sc_col := cfg.get("source_dataset_column_name")) and not (project_cfg or {}).get("source_dataset_column_name") else project_cfg
                    it, lt = prepare_widened_multisource_views(con, tbls, temp_views, cfg=eff_pcfg, uid_col=uid_col), rlt
                else:
                    it, lt = {fa: ft}, "dedupe_only"
                lnk = create_splink_linker(con, it, {**cfg, "link_type": lt, **wf}, td, validate_settings=False)
                tf_sources = [_resolve_tbl(con, t) for t in it.values()]
        if lnk is None:
            dt = f"_fuse_dummy_wide_{uuid.uuid4().hex[:8]}"
            cols = ", ".join(f"{escape_identifier(k)} VARCHAR" for k in keys) or "dummy_col VARCHAR"
            con.execute(f'CREATE OR REPLACE TEMP TABLE "{dt}" ({cols}); INSERT INTO "{dt}" DEFAULT VALUES;')
            lnk = create_splink_linker(con, {dt: dt}, {**cfg, "link_type": "dedupe_only", **wf}, td, validate_settings=False)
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
        names = (str(alias), str(pn or ""), str(getattr(sdf, "templated_name", "")), str(getattr(sdf, "dataset_display_name", "")))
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
    for cmp in getattr(getattr(linker, "_settings_obj", None), "comparisons", None) or ():
        for lv in (cmp.get("comparison_levels") if isinstance(cmp, dict) else getattr(cmp, "comparison_levels", None)) or ():
            sql_cond = lv.get("sql_condition") if isinstance(lv, dict) else getattr(lv, "sql_condition", None)
            if isinstance(sql_cond, str):
                cols.update(_cols_from_fixed_array_sql(sql_cond))
    return cols


def _infer_fixed_double_arrays(pa_l: pa.Table, pa_r: pa.Table, recs_l: list[_Rec], recs_r: list[_Rec], schema_types: tuple[dict[str, str], dict[str, str]], target_cols: set[str]) -> dict[str, str]:
    if not target_cols:
        return {}
    exact, lower = schema_types
    target_lower = {c.lower() for c in target_cols}
    num_cols = {f.name for f in (*pa_l.schema, *pa_r.schema) if _is_numeric_list_field(f)}
    bad_cols = {f.name for f in (*pa_l.schema, *pa_r.schema) if not pa.types.is_null(f.type) and not _is_numeric_list_field(f)}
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


def _linker_uid_col(linker: Linker) -> str:
    so = getattr(linker, "_settings_obj", None)
    cis = getattr(so, "column_info_settings", None)
    for cand in (getattr(cis, "unique_id_column_name", None), getattr(so, "_unique_id_column_name", None)):
        if isinstance(cand, str) and cand:
            return cand
    return "unique_id"


def _typed_rel(
    con: _Con, rel: duckdb.DuckDBPyRelation, null_cols: set[str], schema_types: tuple[dict[str, str], dict[str, str]], opp_types: dict[str, str], *, uid_col: str = "unique_id", fixed_arrays: dict[str, str] | None = None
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
        elif st_type and (_FIXED_ARRAY_RE.search(st_type.strip()) or (col.lower() != uid_low and st_type.strip().upper() != cur_s.strip().upper())):
            exprs.append(f"TRY_CAST({qc} AS {st_type}) AS {qc}")
        elif col.lower() != uid_low and st_type is None and opp_type and opp_type.strip().upper() != cur_s.strip().upper():
            wtype = _widen_type(con, cur_s, opp_type)
            exprs.append(f"TRY_CAST({qc} AS {wtype}) AS {qc}" if wtype.strip().upper() != cur_s.strip().upper() else qc)
        else:
            exprs.append(qc)
    return rel.project(", ".join(exprs)) if exprs else rel


def _score_typed_batch(linker: Linker, recs_l: list[_Rec], recs_r: list[_Rec], *, single: bool = False) -> _c.SplinkDataFrame:
    if (con := _real_linker_con(linker)) is None:
        return linker.inference.score_pair(recs_l[0], recs_r[0]) if single else linker.inference.score_pairs(recs_l, recs_r)
    pa_l, pa_r = pa.Table.from_pylist(recs_l), pa.Table.from_pylist(recs_r)
    rel_l, rel_r = con.from_arrow(pa_l), con.from_arrow(pa_r)
    null_l = {f.name for f in pa_l.schema if pa.types.is_null(f.type)} | {c for c, t in zip(rel_l.columns, rel_l.types, strict=True) if str(t).upper() in ("SQLNULL", "NULL")}
    null_r = {f.name for f in pa_r.schema if pa.types.is_null(f.type)} | {c for c, t in zip(rel_r.columns, rel_r.types, strict=True) if str(t).upper() in ("SQLNULL", "NULL")}
    types_l = {c: str(t) for c, t in zip(rel_l.columns, rel_l.types, strict=True) if c not in null_l}
    types_r = {c: str(t) for c, t in zip(rel_r.columns, rel_r.types, strict=True) if c not in null_r}
    st = _linker_schema_types(linker, con)
    fa = _infer_fixed_double_arrays(pa_l, pa_r, recs_l, recs_r, st, _fixed_array_cmp_cols(linker))
    uid_col = _linker_uid_col(linker)
    api: Any = linker._db_api
    sdf_l: _c.SplinkDataFrame | None = None
    sdf_r: _c.SplinkDataFrame | None = None
    try:
        sdf_l = api.register(_typed_rel(con, rel_l, null_l, st, types_r, uid_col=uid_col, fixed_arrays=fa), table_name=f"__splink__in_{uuid.uuid4().hex[:8]}")
        sdf_r = api.register(_typed_rel(con, rel_r, null_r, st, types_l, uid_col=uid_col, fixed_arrays=fa), table_name=f"__splink__in_{uuid.uuid4().hex[:8]}")
        return linker.inference.score_pair(sdf_l, sdf_r) if single else linker.inference.score_pairs(sdf_l, sdf_r)
    finally:
        _c.drop_sdfs(sdf_l, sdf_r, force=True, evict_linker=linker)


def score_pair_waterfall(linker: Linker, record_l: _Rec, record_r: _Rec) -> _Rec:
    from .training import normalize_splink_chart_spec

    g1 = _c.override_retain_columns(linker, retain_matching=True, retain_intermediate=True)
    pad = dict.fromkeys(record_l.keys() | record_r.keys())
    rec_l, rec_r = {**pad, **record_l}, {**pad, **record_r}
    res = None
    try:
        with g1, _c.prior_only_prediction_guard(linker):
            res = _score_typed_batch(linker, [rec_l], [rec_r], single=True)
            recs = res.as_record_list()
            th = normalize_splink_chart_spec(linker.visualisations.waterfall_chart(recs))
            if "height" in th:
                th["height"] = 210
            for ly in th.get("layer", ()) if isinstance(th.get("layer"), list) else ():
                if isinstance(ly, dict) and "height" in ly:
                    ly["height"] = 210
            ps = th.get("params")
            for p in ps if (len(recs) <= 1 and isinstance(ps, list)) else ():
                if isinstance(p, dict) and p.get("name") == "record_number":
                    p.pop("bind", None)
            return th
    finally:
        _c.drop_sdfs(res)


def _pick_rec(rec: _Rec, col: str) -> Any:
    if col in rec and rec[col] is not None:
        return rec[col]
    clow = col.lower()
    return next((v for k, v in rec.items() if k.lower() == clow and v is not None), None)


def _is_id_like_name(name: str) -> bool:
    nl = name.lower()
    return nl in {"unique_id", "id", "uid", "rec_id", "record_id", "pk"} or nl.endswith(("_id", "_uid", "_key", "_pk"))


def _wide_uid_hints(con: _Con, project_cfg: Mapping[str, Any] | None, input_tables: Any) -> tuple[dict[str, str], dict[str, str], list[str]]:  # noqa: C901  # ponytail: split when next touched
    cfg_by_src: dict[str, str] = {}
    tbl_by_src: dict[str, str] = {}
    extras: list[str] = []
    if isinstance(project_cfg, Mapping):
        for s in project_cfg.get("sources") or ():
            if isinstance(s, Mapping) and isinstance(su := s.get("unique_id_col"), str) and (pk := su.strip()):
                extras.append(pk)
                for k in ("name", "alias"):
                    if isinstance(v := s.get(k), str) and v.strip():
                        cfg_by_src[canonical_source_name(v.strip().lower())] = pk
        if isinstance(top := project_cfg.get("unique_id_column_name"), str) and top.strip():
            extras.append(top.strip())
    if isinstance(input_tables, Mapping):
        for alias, tbl in input_tables.items():
            if isinstance(tbl, str):
                pk = resolve_unique_id_col(con, tbl, project_cfg, source_name=str(alias))
                if _is_id_like_name(pk):
                    tbl_by_src.setdefault(canonical_source_name(str(alias).strip().lower()), pk)
                    extras.append(pk)
    return cfg_by_src, tbl_by_src, list(dict.fromkeys(extras))


def _resolve_wide_uid(rec: _Rec, idx: int, uc: str, sc: str, cfg_by_src: dict[str, str], tbl_by_src: dict[str, str], extras: list[str]) -> Any:
    src_val = v if (v := _pick_rec(rec, sc)) is not None else _pick_rec(rec, "source_dataset")
    src_canon = canonical_source_name(src_val.strip().lower()) if isinstance(src_val, str) and src_val.strip() else ""
    if src_canon and (pk := cfg_by_src.get(src_canon)) and (val := _pick_rec(rec, pk)) is not None:
        return val
    if (val := _pick_rec(rec, uc)) is not None:
        return val
    if src_canon and (pk := tbl_by_src.get(src_canon)) and (val := _pick_rec(rec, pk)) is not None:
        return val
    for pk in extras:
        if (val := _pick_rec(rec, pk)) is not None:
            return val
    return idx


def _canon_keys(uc: str, *iterables: Iterable[str]) -> tuple[list[str], dict[str, str]]:
    cmap: dict[str, str] = {uc.lower(): uc}
    for it in iterables:
        for k in it:
            cmap.setdefault(k.lower(), k)
    return sorted(cmap.values()), cmap


def _canon_rec(rec: _Rec, cmap: dict[str, str]) -> _Rec:
    out: _Rec = {}
    for k, v in rec.items():
        ck = cmap.get(k.lower(), k)
        if ck not in out or v is not None:
            out[ck] = v
    return out


def score_pair_waterfall_from_settings(con: _Con, settings: _Rec, temp_dir: Path | str | None, record_l: _Rec, record_r: _Rec, **kw: Any) -> _Rec:
    uc = str(settings.get("unique_id_column_name") or "unique_id")
    ks, cmap = _canon_keys(uc, record_l, record_r, _extract_model_columns(settings))
    pad = dict.fromkeys(ks)
    project_cfg = kw.get("cfg") if isinstance(kw.get("cfg"), Mapping) else None
    with _wide_linker(con, settings, temp_dir, ks, kw.get("input_tables"), project_cfg=project_cfg) as lnk:
        return score_pair_waterfall(lnk, {**pad, **_canon_rec(record_l, cmap)}, {**pad, **_canon_rec(record_r, cmap)})


def score_pairs_wide(con: _Con, settings: _Rec, temp_dir: Path | str | None, pairs: Sequence[tuple[_Rec, _Rec]], **kw: Any) -> list[_Rec]:  # noqa: C901  # ponytail: split when next touched
    if not pairs:
        return []
    uc = str(settings.get("unique_id_column_name") or "unique_id")
    sc = str(settings.get("source_dataset_column_name") or "source_dataset")
    keys, cmap = _canon_keys(uc, (k for lr, rr in pairs for k in (*lr, *rr)), _extract_model_columns(settings))
    pad = dict.fromkeys(keys)
    canon_pairs = [(_canon_rec(lr, cmap), _canon_rec(rr, cmap)) for lr, rr in pairs]
    project_cfg = kw.get("cfg") if isinstance(kw.get("cfg"), Mapping) else None
    input_tables = kw.get("input_tables")
    cfg_by_src, tbl_by_src, extras = _wide_uid_hints(con, project_cfg, input_tables)
    with _wide_linker(con, settings, temp_dir, keys, input_tables, project_cfg=project_cfg) as lnk:
        scored: dict[tuple[str, str], _Rec] = {}
        for i in range(0, len(canon_pairs), 20):
            chk = canon_pairs[i : i + 20]
            l_in = [{**pad, **clr, uc: f"__fuse_l_{j}"} for j, (clr, _) in enumerate(chk, start=i)]
            r_in = [{**pad, **crr, uc: f"__fuse_r_{j}"} for j, (_, crr) in enumerate(chk, start=i)]
            df = None
            try:
                with _c.prior_only_prediction_guard(lnk):
                    df = _score_typed_batch(lnk, l_in, r_in)
                for rec in df.as_record_list():
                    scored[(str(rec.get(f"{uc}_l", "")), str(rec.get(f"{uc}_r", "")))] = dict(rec)
            except Exception as e:
                logger.debug("Micro-batch score_pairs failed at %d: %s", i, e)
            finally:
                _c.drop_sdfs(df)
        out: list[_Rec] = []
        for idx, ((lr, rr), (clr, crr)) in enumerate(zip(pairs, canon_pairs, strict=True)):
            uid_l = _resolve_wide_uid(lr, idx, uc, sc, cfg_by_src, tbl_by_src, extras)
            uid_r = _resolve_wide_uid(rr, idx, uc, sc, cfg_by_src, tbl_by_src, extras)
            fb_k = (str(uid_l), str(uid_r))
            hit = scored.get((f"__fuse_l_{idx}", f"__fuse_r_{idx}")) or scored.get(fb_k)
            row, sr = (dict(hit) if hit is not None else {}), None
            if hit is None:
                with contextlib.suppress(Exception), _c.prior_only_prediction_guard(lnk):
                    sr = _score_typed_batch(lnk, [{**pad, **clr}], [{**pad, **crr}], single=True)
                    if rl := sr.as_record_list():
                        row = dict(rl[0])
                _c.drop_sdfs(sr)
            for sfx, rec in (("_l", lr), ("_r", rr)):
                for k, v in rec.items():
                    row.setdefault(f"{k}{sfx}", v)
                for sk_base in dict.fromkeys(("source_dataset", sc)):
                    sk = f"{sk_base}{sfx}"
                    if (sv := _pick_rec(rec, sk_base)) is not None:
                        row[sk] = sv
                    elif row.get(sk) == "new_record":
                        row[sk] = None
            row[f"{uc}_l"], row[f"{uc}_r"] = uid_l, uid_r
            out.append(row)
        return out


def _finite_score(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _slt_row(row: _Rec, uc: str, sc: str, pcols: set[str], hidden_low: frozenset[str] = frozenset()) -> _Rec:
    r = {k: v for k, v in row.items() if not k.startswith(("__row", "gamma_", "bf_")) and not (k.endswith(("_l", "_r")) and k[:-2].lower() in hidden_low)}
    r[f"{uc}_l"] = str(r.get(f"{uc}_l") or r.get("unique_id_l") or r.get("uid_l") or "0")
    r[f"{uc}_r"] = str(r.get(f"{uc}_r") or r.get("unique_id_r") or r.get("uid_r") or "0")
    if f"{sc}_l" in r or f"{sc}_r" in r or "source_dataset_l" in r:
        r[f"{sc}_l"] = str(r.get(f"{sc}_l") or r.get("source_dataset_l") or "default")
        r[f"{sc}_r"] = str(r.get(f"{sc}_r") or r.get("source_dataset_r") or "default")
    mw_val = _finite_score(r.get("match_weight"))
    mw = mw_val if mw_val is not None else 0.0
    r["match_weight"] = mw
    mp_val = _finite_score(r.get("match_probability"))
    fb_p = float(1.0 / (1.0 + (2.0 ** (-max(-50.0, min(50.0, mw))))))
    r["match_probability"] = mp_val if mp_val is not None else fb_p
    for col in pcols:
        for s in ("_l", "_r"):
            if r.get(key := f"{col}{s}") is None and not key.startswith("tf_"):
                r[key] = ""
    return r


def _swap_lr(k: str) -> str:
    return f"{k[:-2]}_r" if k.endswith("_l") else (f"{k[:-2]}_l" if k.endswith("_r") else k)


def _is_self_slt_row(r: _Rec, uc: str, sc: str) -> bool:
    same_u = str(r.get(f"{uc}_l", "")) == str(r.get(f"{uc}_r", ""))
    return same_u and (f"{sc}_l" not in r or str(r.get(f"{sc}_l", "")) == str(r.get(f"{sc}_r", "")))


def _strip_holdout_candidate_scores(recs: list[_Rec], uc: str, sc: str) -> list[_Rec]:
    return [r if _is_self_slt_row(r, uc, sc) else {k: v for k, v in r.items() if k.lower() not in {"match_weight", "match_probability"} and not k.lower().startswith(("bf_", "tf_"))} for r in recs]


def _orient_slt_rows(cleaned: list[_Rec], uc: str, sc: str, pcols: set[str], hidden_low: frozenset[str]) -> tuple[list[_Rec], list[_Rec]]:
    cnts: dict[tuple[str, str], int] = {}
    for r in cleaned:
        kl = (str(r.get(f"{sc}_l", "default")), str(r.get(f"{uc}_l", "")))
        kr = (str(r.get(f"{sc}_r", "default")), str(r.get(f"{uc}_r", "")))
        cnts[kl] = cnts.get(kl, 0) + 1
        if kr != kl:
            cnts[kr] = cnts.get(kr, 0) + 1
    fr = (str(cleaned[0].get(f"{sc}_r", "default")), str(cleaned[0].get(f"{uc}_r", "")))
    focal = max(cnts, key=lambda k: (cnts[k], k == fr))
    oriented: list[_Rec] = []
    self_rows: list[_Rec] = []
    for r in cleaned:
        if _is_self_slt_row(r, uc, sc):
            self_rows.append(r)
            continue
        kl = (str(r.get(f"{sc}_l", "default")), str(r.get(f"{uc}_l", "")))
        kr = (str(r.get(f"{sc}_r", "default")), str(r.get(f"{uc}_r", "")))
        oriented.append({_swap_lr(k): v for k, v in r.items()} if (kl == focal and kr != focal) else r)
    if not self_rows:
        sr = dict(oriented[0] if oriented else cleaned[0])
        sr.update({f"{k[:-2]}_l": sr[k] for k in list(sr) if k.endswith("_r")})
        sr["match_weight"] = 20.0
        sr["match_probability"] = 1.0
        self_rows.append(_slt_row(sr, uc, sc, pcols, hidden_low))
    return self_rows, oriented


def _normalize_slt_inputs(comparisons_recs: list[_Rec], settings: _Rec, hidden_columns: Iterable[str] = (), *, model_cols: Sequence[str] | None = None) -> tuple[list[_Rec], _Rec]:
    uc = str(settings.get("unique_id_column_name") or "unique_id")
    sc = str(settings.get("source_dataset_column_name") or "source_dataset")
    sn: _Rec = {
        "unique_id_column_name": uc,
        "source_dataset_column_name": sc,
        "link_type": str(settings.get("link_type") or "dedupe_only"),
        "comparisons": settings.get("comparisons") or [],
        "additional_columns_to_retain": settings.get("additional_columns_to_retain") or [],
        **settings,
    }
    mc_low = {c.lower() for c in (model_cols if model_cols is not None else _extract_model_columns(sn))}
    base_hidden = {"cluster", "ground_truth", "__fuse_truth_cluster", "__raw_rec_id"} | {str(c).strip().lower() for c in hidden_columns if c}
    hidden_low = frozenset(base_hidden - mc_low - {uc.lower(), sc.lower()})
    pcols = {uc}
    for r in comparisons_recs:
        pcols.update(k[:-2] for k in r if k.endswith(("_l", "_r")) and not k.startswith(_SKIP_PFX) and k[:-2].lower() not in hidden_low)
    if not (cleaned := [_slt_row(r, uc, sc, pcols, hidden_low) for r in comparisons_recs]):
        d0 = {f"{uc}_l": "0", f"{uc}_r": "0", "match_weight": 20.0, "match_probability": 1.0}
        d1 = {f"{uc}_l": "0", f"{uc}_r": "1", "match_weight": -10.0, "match_probability": 0.001}
        return [_slt_row(d0, uc, sc, pcols, hidden_low), _slt_row(d1, uc, sc, pcols, hidden_low)], sn
    self_rows, oriented = _orient_slt_rows(cleaned, uc, sc, pcols, hidden_low)
    same_src = any(str(r.get(f"{sc}_l", "d")) == str(r.get(f"{sc}_r", "d")) for r in oriented)
    if sn.get("link_type") == "link_only" and same_src:
        sn["link_type"] = "link_and_dedupe"
    return self_rows + oriented, sn


def _extract_model_columns(nset: _Rec) -> list[str]:  # noqa: C901  # ponytail: split when next touched
    mc: list[str] = []
    for comp in nset.get("comparisons") or ():
        if not isinstance(comp, dict) and callable(gc := getattr(comp, "get_comparison", None)):
            with contextlib.suppress(Exception):
                comp = gc("duckdb").as_dict()
        if not isinstance(comp, dict):
            continue
        cn = comp.get("output_column_name") or comp.get("column_name")
        if isinstance(cn, str) and cn and cn not in mc:
            mc.append(cn)
        for lv in comp.get("comparison_levels") or ():
            if not isinstance(lv, dict):
                continue
            if isinstance(tfc := lv.get("tf_adjustment_column"), str) and tfc and tfc not in mc:
                mc.append(tfc)
            cond_s = str(lv.get("sql_condition") or "")
            for m in re.findall(r'"?([A-Za-z0-9_]+)_(?:l|r)"?', cond_s):
                if m not in mc and not m.startswith(_SKIP_PFX[:3]):
                    mc.append(m)
    return mc


def _slt_bridge_js(n_json: str, ac_j: str, vc_j: str, uc_j: str, sc_j: str, *, initial_scores_visible: bool = False, holdout_locked: bool = False) -> str:
    hl_j = "true" if holdout_locked else "false"
    iv_j = "true" if initial_scores_visible and not holdout_locked else "false"
    return (
        f"const FUSE_HOLDOUT_LOCKED = {hl_j}; "
        f"window.FUSE_NONCE = {n_json}; window.FUSE_SCORES_VISIBLE = FUSE_HOLDOUT_LOCKED ? false : Boolean({iv_j}); "
        f"window.FUSE_ALL_COLUMNS = {ac_j}; window.FUSE_VISIBLE_COLUMNS = {vc_j}; "
        f"const FUSE_UID_COL = {uc_j}, FUSE_SRC_COL = {sc_j}; "
        '(Array.isArray(window.pairwise_comparison_data_from_splink) ? window.pairwise_comparison_data_from_splink : []).forEach(r => { if (r && typeof r === "object") { if (typeof r.match_weight !== "number") r.match_weight = 0; if (typeof r.match_probability !== "number") r.match_probability = 0.5; } }); '
        "window.__fuse_output_data = Array.isArray(window.pairwise_comparison_data_from_splink) ? window.pairwise_comparison_data_from_splink.slice() : []; "
        "const emittedLabelScores = new Map(); let hasSeededInitialOutput = false, isEnhancingDom = false; "
        'function rowUid(row, side) { if (!row) return ""; const v = row[FUSE_UID_COL + "_" + side] ?? row["unique_id_" + side] ?? row["uid_" + side]; return v !== undefined && v !== null ? String(v) : ""; } '
        'function rowSrc(row, side) { if (!row) return "default"; const v = row[FUSE_SRC_COL + "_" + side] ?? row["source_dataset_" + side] ?? row["src_" + side]; return v !== undefined && v !== null && String(v) !== "" ? String(v) : "default"; } '
        "function enhanceSltTable() { if (isEnhancingDom) return; isEnhancingDom = true; try { "
        'const skip = ".col_clerical_match_score, .col_notes_input, .col_match_weight, .col_match_probability, .col_model_truth_status, .col_unique_id, .col_source_dataset"; '
        'document.querySelectorAll("#main-interface-table tr.original_record_row td.original_record_cell, #main-interface-table tr.potential_match_table_row td").forEach(td => { '
        'if (td.matches(skip) || td.classList.contains("col_" + FUSE_UID_COL) || td.classList.contains("col_" + FUSE_SRC_COL)) return; if (!td.querySelector(".fuse-null-glyph") && (!td.textContent || td.textContent.trim() === "")) td.innerHTML = \'<span class="fuse-null-glyph" aria-label="null">\\u2205</span>\'; '
        'if (td.parentElement && td.parentElement.classList.contains("potential_match_table_row")) { '
        'const rawBg = td.dataset.fuseOrigBg !== undefined ? td.dataset.fuseOrigBg : (td.style.backgroundColor || ""); '
        'if (td.dataset.fuseOrigBg === undefined) td.dataset.fuseOrigBg = rawBg; if (td.style.backgroundColor) td.style.removeProperty("background-color"); '
        'td.classList.remove("fuse-cell-exact", "fuse-cell-fuzzy", "fuse-cell-mismatch", "fuse-cell-neutral"); '
        "const m = rawBg.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)/i); "
        "if (m) { const r = Number(m[1]), g = Number(m[2]), b = Number(m[3]); "
        'if (r >= 245 && g >= 245 && b >= 245) td.classList.add("fuse-cell-neutral"); '
        'else if (g > r + 20 && g > b + 15) td.classList.add("fuse-cell-exact"); '
        'else if (r > b + 35 && g > b + 20) td.classList.add("fuse-cell-fuzzy"); '
        'else if (r > g + 25) td.classList.add("fuse-cell-mismatch"); } '
        'else if (/^#(3c3|33cc33|22c55e)/i.test(rawBg.trim())) td.classList.add("fuse-cell-exact"); } }); '
        "} finally { isEnhancingDom = false; } } "
        "function applyColumnVisibility(visibleCols) { if (!Array.isArray(visibleCols)) return; window.FUSE_VISIBLE_COLUMNS = visibleCols; "
        'const visSet = new Set(visibleCols), ths = Array.from(document.querySelectorAll("#main-interface-table tr:nth-child(2) th")); '
        '(Array.isArray(window.FUSE_ALL_COLUMNS) ? window.FUSE_ALL_COLUMNS : []).forEach(col => { const show = visSet.has(col), safeCol = (typeof CSS !== "undefined" && typeof CSS.escape === "function") ? CSS.escape(col) : String(col).replace(/[^a-zA-Z0-9_-]/g, "\\\\$&"); '
        'document.querySelectorAll("#main-interface-table .col_" + safeCol).forEach(el => el.classList.toggle("fuse-col-hidden", !show)); '
        'ths.forEach(th => { if (th.textContent && th.textContent.trim() === col) th.classList.toggle("fuse-col-hidden", !show); }); }); } '
        'function notifyAvailableColumns() { if (window.parent && window.parent !== window) window.parent.postMessage({ type: "FUSE.columns", nonce: window.FUSE_NONCE, scores_visible: Boolean(window.FUSE_SCORES_VISIBLE), all_columns: window.FUSE_ALL_COLUMNS, visible_columns: window.FUSE_VISIBLE_COLUMNS }, "*"); } '
        'function isSelfRow(row) { return !row || (rowUid(row, "l") === rowUid(row, "r") && rowSrc(row, "l") === rowSrc(row, "r")); } '
        'function rowPairKey(row) { return `${rowSrc(row, "l")}:${rowUid(row, "l")}:${rowSrc(row, "r")}:${rowUid(row, "r")}`; } '
        'function trUid(d) { if (!d) return ""; const v = d[FUSE_UID_COL] ?? d.unique_id ?? d.uid; return v !== undefined && v !== null ? String(v) : ""; } '
        'function trSrc(d) { if (!d) return ""; const v = d[FUSE_SRC_COL] ?? d.source_dataset ?? d.src; return v !== undefined && v !== null && String(v) !== "" ? String(v) : ""; } '
        'function hasSrcArgs(sL, sR) { return (sL !== undefined && sL !== null && String(sL) !== "") || (sR !== undefined && sR !== null && String(sR) !== ""); } '
        'function pairMatch(r, uL, uR, sL, sR, hasSrc) { if (!r || isSelfRow(r)) return false; const rl = rowUid(r, "l"), rr = rowUid(r, "r"), sl = rowSrc(r, "l"), sr = rowSrc(r, "r"), defOk = sL === "default" && sR === "default" && sl === sr; return (rl === uL && rr === uR && (!hasSrc || defOk || (sl === sL && sr === sR))) || (rl === uR && rr === uL && (!hasSrc || defOk || (sl === sR && sr === sL))); } '
        'function getFocal(rows) { const init = Array.isArray(window.pairwise_comparison_data_from_splink) ? window.pairwise_comparison_data_from_splink : [], sr = init.find(r => r && isSelfRow(r)) || rows.find(r => r && isSelfRow(r)); if (sr) return { uid: rowUid(sr, "l"), src: rowSrc(sr, "l") }; const r0 = rows.find(Boolean); if (r0 && r0.original_record_unique_id !== undefined && r0.original_record_unique_id !== null) { const fs = r0.original_record_source_dataset; return { uid: String(r0.original_record_unique_id), src: fs !== undefined && fs !== null && String(fs) !== "" ? String(fs) : "default" }; } return null; } '
        "function postFuseLabels(rows) { const allRows = Array.isArray(rows) ? rows : []; "
        "if (!hasSeededInitialOutput && rows === window.__fuse_output_data) { hasSeededInitialOutput = true; allRows.forEach(r => { if (r && !isSelfRow(r) && r.clerical_match_score !== undefined) emittedLabelScores.set(rowPairKey(r), r.clerical_match_score); }); setTimeout(() => { enhanceSltTable(); applyColumnVisibility(window.FUSE_VISIBLE_COLUMNS); notifyAvailableColumns(); }, 0); return; } "
        'if (window.parent && window.parent !== window) { const changed = allRows.filter(r => { if (!r || isSelfRow(r) || r.clerical_match_score === undefined) return false; const k = rowPairKey(r); if (emittedLabelScores.get(k) === r.clerical_match_score) return false; emittedLabelScores.set(k, r.clerical_match_score); return true; }).map(r => Object.assign({}, r, { unique_id_l: rowUid(r, "l"), unique_id_r: rowUid(r, "r"), source_dataset_l: rowSrc(r, "l"), source_dataset_r: rowSrc(r, "r") })); if (!changed.length) return; '
        'const sv = Boolean(window.FUSE_SCORES_VISIBLE); window.parent.postMessage({ type: "FUSE.labels", nonce: window.FUSE_NONCE, scores_visible: sv, rows: changed }, "*"); } } '
        "window.postFuseLabels = postFuseLabels; "
        'window.dispatchFuseLabel = function(uid_l, uid_r, score, src_l, src_r) { hasSeededInitialOutput = true; const rows = Array.isArray(window.__fuse_output_data) ? window.__fuse_output_data.slice() : [], uL = String(uid_l ?? ""), uR = String(uid_r ?? ""), hasSrc = hasSrcArgs(src_l, src_r), sL = src_l ? String(src_l) : "default", sR = src_r ? String(src_r) : "default", idx = rows.findIndex(r => pairMatch(r, uL, uR, sL, sR, hasSrc)); let rowObj; '
        'if (idx >= 0) { emittedLabelScores.delete(rowPairKey(rows[idx])); rowObj = Object.assign({}, rows[idx], { clerical_match_score: score }); rows[idx] = rowObj; } else { rowObj = { unique_id_l: uid_l, unique_id_r: uid_r, source_dataset_l: sL, source_dataset_r: sR, clerical_match_score: score }; rowObj[FUSE_UID_COL + "_l"] = uid_l; rowObj[FUSE_UID_COL + "_r"] = uid_r; rowObj[FUSE_SRC_COL + "_l"] = sL; rowObj[FUSE_SRC_COL + "_r"] = sR; emittedLabelScores.delete(rowPairKey(rowObj)); rows.push(rowObj); } window.__fuse_output_data = rows; postFuseLabels([rowObj]); '
        'if (window.parent && window.parent !== window) window.parent.postMessage({ type: "label_decision", nonce: window.FUSE_NONCE, uid_l, uid_r, src_l: sL, src_r: sR, clerical_match_score: score, scores_visible: Boolean(window.FUSE_SCORES_VISIBLE) }, "*"); }; '
        'window.addEventListener("DOMContentLoaded", () => { const tableEl = document.querySelector("#observablehq-table-interface"); if (tableEl) { tableEl.addEventListener("change", e => { if (e.isTrusted) { hasSeededInitialOutput = true; postFuseLabels(window.__fuse_output_data); } }); let rafId = 0; new MutationObserver(() => { if (isEnhancingDom || rafId) return; rafId = requestAnimationFrame(() => { rafId = 0; if (!isEnhancingDom) { enhanceSltTable(); applyColumnVisibility(window.FUSE_VISIBLE_COLUMNS); } }); }).observe(tableEl, { childList: true, subtree: true }); } enhanceSltTable(); applyColumnVisibility(window.FUSE_VISIBLE_COLUMNS); notifyAvailableColumns(); }); '
        'window.addEventListener("message", event => { if (event.source !== window.parent) return; const data = event.data; if (!data || data.nonce !== window.FUSE_NONCE) return; '
        'if (data.type === "FUSE.set_theme") { const l = data.theme === "light"; document.documentElement.classList.toggle("fuse-light", l); document.body.classList.toggle("fuse-light", l); return; } '
        'if (data.type === "FUSE.set_visible_columns" && Array.isArray(data.visible_columns)) { applyColumnVisibility(data.visible_columns); return; } '
        'if (data.type === "slt:set-scores-visible" || data.type === "toggle_scores" || data.type === "set_scores_visible") { const sv = FUSE_HOLDOUT_LOCKED ? false : (data.scores_visible !== undefined ? Boolean(data.scores_visible) : (data.visible !== undefined ? Boolean(data.visible) : !window.FUSE_SCORES_VISIBLE)); window.FUSE_SCORES_VISIBLE = window.SHOW_SPLINK_PREDICTIONS = sv; document.body.classList.toggle("scores-hidden", !sv); const b = document.getElementById("slt-blind-banner"); if (b) b.style.display = sv ? "none" : "block"; return; } '
        'if (data.type === "FUSE.decision" || data.type === "FUSE.select_pair") { const rows = Array.isArray(window.__fuse_output_data) ? window.__fuse_output_data.slice() : [], uidL = String(data.uid_l ?? ""), uidR = String(data.uid_r ?? ""), hasSrc = hasSrcArgs(data.src_l, data.src_r), sL = data.src_l ? String(data.src_l) : "default", sR = data.src_r ? String(data.src_r) : "default", matchFn = r => pairMatch(r, uidL, uidR, sL, sR, hasSrc), idx = rows.findIndex(matchFn), nonSelfIdx = rows.filter(r => !isSelfRow(r)).findIndex(matchFn), focal = getFocal(rows), srcChk = hasSrc && !(sL === "default" && sR === "default" && focal && focal.src !== "default"), lFocal = Boolean(focal && uidL === focal.uid && (!srcChk || sL === focal.src)), rFocal = Boolean(focal && uidR === focal.uid && (!srcChk || sR === focal.src)); '
        'let candUid = "", candSrc = ""; if (lFocal && !rFocal) { candUid = uidR; candSrc = srcChk ? sR : ""; } else if (rFocal && !lFocal) { candUid = uidL; candSrc = srcChk ? sL : ""; } else if (idx >= 0 && focal) { const mr = rows[idx], rNotF = rowUid(mr, "r") !== focal.uid || rowSrc(mr, "r") !== focal.src; candUid = rowUid(mr, rNotF ? "r" : "l"); candSrc = rowSrc(mr, rNotF ? "r" : "l"); } '
        'const pmTrs = Array.from(document.querySelectorAll("#observablehq-table-interface tr.potential_match_table_row")), allTrs = pmTrs.length ? pmTrs : Array.from(document.querySelectorAll("#observablehq-table-interface tbody tr:not(.original_record_row):not(.potential_matches_spacer_row)")), targetTr = (candUid !== "" ? allTrs.find(tr => { const d = tr.__data__, u = trUid(d), s = trSrc(d); return u === candUid && (!candSrc || !s || s === candSrc); }) : null) || (nonSelfIdx >= 0 ? allTrs[nonSelfIdx] : null); '
        'if (data.type === "FUSE.decision") { const score = data.clerical_match_score !== undefined ? data.clerical_match_score : (data.decision === "match" ? 1.0 : (data.decision === "non_match" ? 0.0 : null)); if (idx >= 0) { rows[idx] = Object.assign({}, rows[idx], { clerical_match_score: score }); window.__fuse_output_data = rows; emittedLabelScores.set(rowPairKey(rows[idx]), score); } if (targetTr && score !== null && score !== undefined) { const ctrl = targetTr.querySelector("form.__ns__, input, select"); if (ctrl) { ctrl.value = score; ctrl.dispatchEvent(new Event("input", { bubbles: true })); ctrl.dispatchEvent(new Event("change", { bubbles: true })); } } } '
        'if (targetTr && typeof targetTr.scrollIntoView === "function") targetTr.scrollIntoView({ block: "nearest" }); } }); '
        'const FUSE_HOTKEYS = new Set(["m", "y", "1", "n", "2", "u", "3", "b", "arrowright", "arrowleft", "backspace", "escape"]); '
        'window.addEventListener("keydown", e => { if (!e || e.defaultPrevented || e.repeat || e.altKey || e.shiftKey || !window.parent || window.parent === window) return; '
        'const rawKey = typeof e.key === "string" ? e.key : "", low = rawKey.toLowerCase(), isModZ = Boolean((e.ctrlKey || e.metaKey) && low === "z"); '
        "if ((e.ctrlKey || e.metaKey) && !isModZ) return; if (!isModZ && !FUSE_HOTKEYS.has(low)) return; "
        'const t = e.target, tag = t && typeof t.tagName === "string" ? t.tagName.toUpperCase() : ""; '
        'if ((tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || Boolean(t && t.isContentEditable)) && low !== "escape") return; '
        'if (typeof e.preventDefault === "function") e.preventDefault(); '
        'window.parent.postMessage({ type: "FUSE.hotkey", nonce: window.FUSE_NONCE, key: isModZ ? "mod+z" : rawKey }, "*"); });'
    )


def _slt_body_header(n_attr: str, *, initial_vis: bool, holdout_locked: bool) -> str:
    b_cls = "" if initial_vis else ' class="scores-hidden"'
    b_disp = "none" if initial_vis else "block"
    b_txt = "Blind Holdout Mode Locked — Model predictions hidden to prevent annotator bias" if holdout_locked else "Blind Review Mode Active — Model predictions hidden (press B or toggle Blind Mode to reveal)"
    return f'<body{b_cls}>\n<div id="fuse-labelling-tool-root" data-fuse-nonce="{n_attr}" style="display:none"><h3>FUSE Labelling Tool</h3></div>\n<div id="slt-blind-banner" style="display:{b_disp}">{b_txt}</div>'


def _stamp_script_nonces(raw_html: str, n_attr: str) -> str:
    return re.sub(r"<script(?![^>]*\bnonce=)(?=\s|>)", f'<script nonce="{n_attr}"', raw_html, flags=re.I)


def render_labelling_tool_html(comparisons_recs: list[_Rec], settings: _Rec, nonce: str, show_predictions: bool = False, *, hidden_columns: Iterable[str] = (), holdout_locked: bool = False) -> str:
    jfh: Any = _c.json_for_html
    mc = _extract_model_columns(settings)
    recs, nset = _normalize_slt_inputs(comparisons_recs, settings, hidden_columns, model_cols=mc)
    uc = str(nset.get("unique_id_column_name") or "unique_id")
    sc = str(nset.get("source_dataset_column_name") or "source_dataset")
    if holdout_locked:
        recs = _strip_holdout_candidate_scores(recs, uc, sc)
    mc_low = {c.lower() for c in mc}
    sys_c, r0 = (uc, sc, "match_weight", "match_probability"), (recs[0] if recs else ())
    ac = [c for k in r0 if k.endswith("_l") and not k.startswith(_SKIP_PFX) and (c := k[:-2]) not in sys_c]
    vc = ([c for c in ac if c.lower() in mc_low] or list(ac)) if mc_low else list(ac)
    n_attr, n_json = html.escape(str(nonce), quote=True), str(jfh(str(nonce)))
    lt_dir = resolve_resources_dir() / "labelling_tool"
    assets = {fn: p.read_text("utf-8") if (p := lt_dir / fn).is_file() else _c.read_splink_labelling_resource(fn) for fn in ("slt.js", "d3.js", "stdlib.js")}
    mount_preds = not holdout_locked
    initial_vis = bool(show_predictions) and not holdout_locked
    td: _Rec = {
        "slt": assets["slt.js"],
        "d3": assets["d3.js"],
        "stdlib": assets["stdlib.js"],
        **_c.labelling_template_fragments(view_in_jupyter=False, show_splink_predictions_in_interface=mount_preds),
        "pairwise_comparison_data": jfh(recs, cls=_c.EverythingEncoder),
        "splink_settings_data": jfh(nset, cls=_c.EverythingEncoder),
        "show_predictions": jfh(mount_preds),
        "fuse_nonce": n_attr,
        "fuse_nonce_json": n_json,
    }
    tpl = (lt_dir / "template.html").read_text(encoding="utf-8") if (lt_dir / "template.html").is_file() else _c.read_splink_labelling_resource("template.html")
    rendered = _stamp_script_nonces(tpl, n_attr).replace('"@@{fuse_nonce}"', "@@{fuse_nonce_json}")
    rendered = re.sub(r"@@\{(\w+)\}", lambda m: str(td.get(m.group(1), m.group(0))), rendered)
    rendered = rendered.replace("<title>Splink Clerical Labelling Tool (FUSE Offline Bundle)</title>", "<title>FUSE Labelling Tool</title>")
    hdr = _slt_body_header(n_attr, initial_vis=initial_vis, holdout_locked=holdout_locked)
    bridge = _slt_bridge_js(n_json, str(jfh(ac)), str(jfh(vc)), str(jfh(uc)), str(jfh(sc)), initial_scores_visible=initial_vis, holdout_locked=holdout_locked)
    tail = f'{_FUSE_SLT_CSS}<script nonce="{n_attr}">\n{bridge}\n</script></body>'
    rendered = rendered.replace("<body>", hdr, 1).replace("</body>", tail, 1)
    return re.sub(_GF2, "", re.sub(_GF1, "", rendered, flags=re.I), flags=re.I)
