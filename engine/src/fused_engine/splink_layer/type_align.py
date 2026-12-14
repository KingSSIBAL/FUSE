"""DuckDB schema-alignment and multi-source column type-widening helpers."""

from __future__ import annotations

import contextlib
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from sqlglot import exp

from fused_engine.sqlutil import escape_identifier, resolve_unique_id_col

if TYPE_CHECKING:
    import duckdb

type _Con = duckdb.DuckDBPyConnection

_ARRAY_DIMS_RE = re.compile(r"(?:\[\d*\])+$")
_ARRAY_TOK_RE = re.compile(r"\[\d*\]")
_NULL_TYPES = frozenset({"SQLNULL", "NULL", '"NULL"'})
_LIST_DTYPES = frozenset({exp.DataType.Type.ARRAY, exp.DataType.Type.LIST})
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
    **dict.fromkeys(
        (
            "DATE",
            "DATETIME",
            "TIMESTAMP",
            "TIMESTAMPTZ",
            "TIMESTAMP_TZ",
            "TIMESTAMP WITH TIME ZONE",
            "TIMESTAMP WITHOUT TIME ZONE",
            "TIMESTAMP_S",
            "TIMESTAMP_MS",
            "TIMESTAMP_NS",
            "TIMESTAMP_SEC",
            "TIMESTAMP_US",
        ),
        "datetime",
    ),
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


def _resolve_tbl(con: _Con, ref: str) -> str:
    for cand in (ref, f"src_{ref[5:]}") if ref.startswith("norm_") else (ref,):
        with contextlib.suppress(Exception):
            con.execute(f"DESCRIBE {escape_identifier(cand)}")
            return cand
    return ref


def describe_cols_types(con: _Con, target: Any) -> list[tuple[str, str]]:
    """Return `(column_name, sql_type)` pairs for a DuckDB table name or relation."""
    if isinstance(target, str):
        return [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {escape_identifier(target)}").fetchall()]
    return [(str(c), str(t)) for c, t in zip(target.columns, target.types, strict=True)]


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
    return all(
        isinstance(a, exp.DataType) and isinstance(b, exp.DataType) and _dt_compatible(con, a, b)
        for a, b in zip(e1, e2, strict=True)
    )


def _list_compatible(con: _Con, dt1: exp.DataType, dt2: exp.DataType) -> bool:
    if dt1.this not in _LIST_DTYPES or dt2.this not in _LIST_DTYPES:
        return False
    if (dt1.args.get("values") or []) != (dt2.args.get("values") or []):
        return False
    return _children_compatible(con, dt1.expressions, dt2.expressions, 1)


def _struct_compatible(con: _Con, dt1: exp.DataType, dt2: exp.DataType) -> bool:
    if dt1.this != dt2.this or (f1 := _struct_fields(dt1)) is None or (f2 := _struct_fields(dt2)) is None:
        return False
    return all(_dt_compatible(con, f1[k], f2[k]) for k in f1.keys() & f2.keys())


def _union_compatible(con: _Con, dt1: exp.DataType, dt2: exp.DataType) -> bool:
    if dt1.this != dt2.this:
        return False
    c1 = _canonical_typeof(con, dt1.sql(dialect="duckdb"))
    return c1 is not None and c1 == _canonical_typeof(con, dt2.sql(dialect="duckdb"))


def _dt_compatible(con: _Con, dt1: exp.DataType, dt2: exp.DataType) -> bool:
    t1, t2 = dt1.this, dt2.this
    if exp.DataType.Type.NULL in (t1, t2):
        return True
    if t1 in _LIST_DTYPES or t2 in _LIST_DTYPES:
        return _list_compatible(con, dt1, dt2)
    if exp.DataType.Type.MAP in (t1, t2):
        return t1 == t2 and _children_compatible(con, dt1.expressions, dt2.expressions, 2)
    if exp.DataType.Type.STRUCT in (t1, t2):
        return _struct_compatible(con, dt1, dt2)
    if exp.DataType.Type.UNION in (t1, t2):
        return _union_compatible(con, dt1, dt2)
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
        return f"VARCHAR{sfx}"
    if _type_family(b1) == "union":
        canon = _canonical_typeof(con, b1)
        return f"{canon}{sfx}" if canon is not None and canon == _canonical_typeof(con, b2) else f"VARCHAR{sfx}"
    q1, q2 = f"{b1}{sfx}", f"{b2}{sfx}"
    with contextlib.suppress(Exception):
        if row := con.execute(
            f"SELECT typeof(u) FROM (SELECT NULL::{q1} AS u UNION ALL SELECT NULL::{q2} AS u) LIMIT 1"  # noqa: S608
        ).fetchone():
            return str(row[0])
    return f"VARCHAR{sfx}"


_widen_type = widen_type


def widened_union_cols(
    con: _Con,
    keys: Sequence[str],
    t_desc: Mapping[str, Sequence[tuple[str, str]]],
    *,
    skip_col_low: str | frozenset[str] | set[str] | None = None,
) -> dict[str, tuple[str, str]]:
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


def union_proj_exprs(
    union_cols: Mapping[str, tuple[str, str]],
    cols_types: Sequence[tuple[str, str]],
    *,
    col_override: tuple[str, str, str] | None = None,
) -> list[str]:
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


def deterministic_synth_uid_expr(cols_types: Sequence[tuple[str, str]]) -> str:
    """Build a deterministic `__fuse_uid` SQL expression anchored on `__row` or full-row `ORDER BY`."""
    if (row_col := next((cn for cn, _ in cols_types if cn.lower() == "__row"), None)) is not None:
        return f"{escape_identifier(row_col)} AS __fuse_uid"
    order_cols = ", ".join(escape_identifier(cn) for cn, _ in cols_types if cn.lower() != "__fuse_uid")
    return (
        f"row_number() OVER (ORDER BY {order_cols}) AS __fuse_uid"
        if order_cols
        else "row_number() OVER (ORDER BY 1) AS __fuse_uid"
    )


def project_union_targets(
    con: _Con,
    it_map: Mapping[str, Any],
    t_desc: Mapping[str, list[tuple[str, str]]],
    *,
    synth_uid: bool,
    skip_src_cols: frozenset[str] = frozenset({"source_dataset"}),
) -> tuple[dict[str, duckdb.DuckDBPyRelation], dict[str, tuple[str, str]]]:
    """Build type-aligned DuckDB relations across `it_map` for multi-source blocking/prior analysis."""
    base_skip: frozenset[str] = frozenset({"__fuse_uid"}) if synth_uid else frozenset()
    union_cols = widened_union_cols(
        con, list(it_map), t_desc, skip_col_low=skip_src_cols | base_skip
    ) or widened_union_cols(con, list(it_map), t_desc, skip_col_low=base_skip or None)
    tgt_map: dict[str, duckdb.DuckDBPyRelation] = {}
    for k, v in it_map.items():
        exprs = union_proj_exprs(union_cols, t_desc[k])
        if synth_uid:
            exprs.insert(0, deterministic_synth_uid_expr(t_desc[k]))
        proj = ", ".join(exprs)
        tgt_map[k] = con.sql(f"SELECT {proj} FROM {escape_identifier(v)}") if isinstance(v, str) else v.project(proj)  # noqa: S608
    return tgt_map, union_cols


def drop_temp_views(con: _Con | None, temp_views: Sequence[str]) -> None:
    """Drop temporary DuckDB views created for multi-source schema alignment."""
    if con is None or not temp_views:
        return
    for vn in temp_views:
        with contextlib.suppress(Exception):
            con.execute(f"DROP VIEW IF EXISTS {escape_identifier(vn)}")


def _widened_uid_overrides(
    con: _Con,
    resolved: Mapping[str, str],
    t_desc: Mapping[str, Sequence[tuple[str, str]]],
    cfg: Mapping[str, Any] | None,
    uid_col: str | None,
) -> tuple[dict[str, tuple[str, str]], str | None]:
    if cfg is None or not uid_col:
        return {}, None
    uid_low = uid_col.lower()
    cols_map = {k: {cn.lower(): (cn, ct) for cn, ct in t_desc[k]} for k in resolved}
    cfg_src_uids = {
        str(u).strip().lower()
        for s in (cfg.get("sources") or ())
        if isinstance(s, Mapping) and isinstance(u := s.get("unique_id_col"), str) and u.strip()
    }
    if uid_low not in cfg_src_uids and all(uid_low in cm for cm in cols_map.values()):
        return {}, None
    src_pks = {
        k: cols_map[k][su_l]
        for k, act in resolved.items()
        if (su_l := resolve_unique_id_col(con, act, cfg=cfg, source_name=k).lower()) in cols_map[k]
    }
    if not src_pks or not any(pk.lower() != uid_low for pk, _ in src_pks.values()):
        return {}, None
    pk_types = [ct for _, ct in src_pks.values()]
    pk_type = pk_types[0]
    for ct in pk_types[1:]:
        if pk_type.strip().upper() != ct.strip().upper():
            pk_type = widen_type(con, pk_type, ct)
    return {k: pk for k, pk in src_pks.items() if pk[0].lower() != uid_low}, pk_type


def prepare_widened_multisource_views(
    con: _Con,
    input_tables: Mapping[str, str] | Sequence[str],
    temp_views: list[str],
    *,
    cfg: Mapping[str, Any] | None = None,
    uid_col: str | None = None,
) -> dict[str, str]:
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
    if (
        not overrides
        and not has_src_col
        and len({frozenset((c.lower(), ct.upper()) for c, ct in cs) for cs in t_desc.values()}) <= 1
    ):
        return it_map
    union_cols = widened_union_cols(con, list(it_map), t_desc, skip_col_low=skip_src) or widened_union_cols(
        con, list(it_map), t_desc
    )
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
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {escape_identifier(vn)} AS SELECT {', '.join(exprs)} FROM {escape_identifier(act)}"  # noqa: S608
        )
        temp_views.append(vn)
        created_by_act[cache_key] = vn
        out[k] = vn
    return out
