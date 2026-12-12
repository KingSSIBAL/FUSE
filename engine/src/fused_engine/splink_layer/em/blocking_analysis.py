"""Splink blocking analysis adapters for pair counts and N-largest blocks."""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import splink.blocking_analysis as ba
import sqlglot
from splink import DuckDBAPI
from sqlglot import exp

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.settings import _build_blocking_rule_creator, create_custom_blocking_rule
from fused_engine.splink_layer.type_align import (
    describe_cols_types,
    project_union_targets,
    union_proj_exprs,
    widened_union_cols,
)
from fused_engine.sqlutil import (
    drop_rel,
    escape_identifier,
    normalize_link_mode,
    resolve_unique_id_col,
    validate_arrays_to_explode,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

type _Rec = dict[str, Any]
SPLINK_BLOCKING_ANALYSIS_LOCK = _c.SPLINK_BLOCKING_ANALYSIS_LOCK


def _build_ba_brs(engine_sqls: Sequence[Any]) -> list[Any]:
    brs: list[Any] = []
    for r in engine_sqls:
        if r and (not isinstance(r, str) or r.strip()):
            b = _build_blocking_rule_creator(r)
            brs.extend(b if isinstance(b, list) else [b])
    return brs


def _register_ba_sdfs(raw: Any, api: DuckDBAPI, use_t: list[str], kw: Mapping[str, Any]) -> tuple[list[Any], str]:
    tok, t_desc = uuid.uuid4().hex[:8], {t: describe_cols_types(raw, t) for t in use_t}
    cfg = kw.get("cfg") if isinstance(kw.get("cfg"), Mapping) else None
    uid_col = str(
        kw.get("unique_id_col") or (resolve_unique_id_col(raw, use_t[0], cfg) if cfg is not None else "unique_id")
    )
    t_col_sets = [{c.lower() for c, _ in t_desc[t]} for t in use_t]
    synth_uid = uid_col.lower() == "__fuse_uid" or not all(uid_col.lower() in cs for cs in t_col_sets)
    eff_in = "__fuse_uid" if synth_uid else uid_col
    if len(use_t) > 1 or synth_uid:
        rels, union_cols = project_union_targets(raw, {t: t for t in use_t}, t_desc, synth_uid=synth_uid)
        eff_uid = "__fuse_uid" if synth_uid else union_cols[eff_in.lower()][0]
        return [
            api.register(rels[t], dataset_display_name=t, table_name=f"_fuse_ba_{i}_{tok}") for i, t in enumerate(use_t)
        ], eff_uid
    eff_uid = next((c for c, _ in t_desc[use_t[0]] if c.lower() == eff_in.lower()), eff_in)
    return [
        api.register(raw.table(t), dataset_display_name=t, table_name=f"_fuse_ba_{i}_{tok}")
        for i, t in enumerate(use_t)
    ], eff_uid


@contextlib.contextmanager
def _splink_blocking_sdfs(
    con: object, tables: list[str], engine_sqls: Sequence[Any], kw: Mapping[str, Any]
) -> Iterator[tuple[list[Any], _Rec] | None]:
    raw: Any = getattr(con, "_raw", con)
    api, lt_in = DuckDBAPI(connection=raw), normalize_link_mode(kw.get("link_type"))
    multi = lt_in in ("link", "link_only", "link_and_dedupe") and len(tables) >= 2
    lt: Any = ("link_only" if lt_in == "link" else lt_in) if multi else "dedupe_only"
    brs = _build_ba_brs(engine_sqls)
    if not brs:
        yield None
        return
    sdfs, eff_uid = _register_ba_sdfs(raw, api, tables if multi else tables[:1], kw)
    try:
        ak: _Rec = {
            "blocking_rules": brs,
            "link_type": lt,
            "unique_id_column_name": eff_uid,
            "record_sample_proportion": float(kw.get("record_sample_proportion", 1.0)),
        }
        yield sdfs, ak
    finally:
        with contextlib.suppress(Exception):
            raw.unregister("result_df")
        drop_rel(raw, "result_df")
        _c.drop_sdfs(*sdfs, force=True)
        _c.drop_created_tables(raw, api)


def count_splink_comparisons_from_blocking_rules(
    con: object, tables: list[str], engine_sqls: Sequence[Any], **kw: Any
) -> list[_Rec]:
    with _splink_blocking_sdfs(con, tables, engine_sqls, kw) as ctx:
        if ctx is None:
            return []
        sdfs, ak = ctx
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            return cast(
                "list[_Rec]", ba.count_comparisons_from_blocking_rules(sdfs if len(sdfs) > 1 else sdfs[0], **ak)
            )


def _rewrite_col_for_table(col: exp.Column, t_cols: set[str], allowed_sides: frozenset[str]) -> bool:
    tbl = (col.table or "").lower()
    name = col.name.lower()
    if tbl in ("l", "left") and "l" not in allowed_sides:
        return False
    if tbl in ("r", "right") and "r" not in allowed_sides:
        return False
    if not tbl and name not in t_cols and name.endswith(("_l", "_r")):
        if (name.endswith("_l") and "l" not in allowed_sides) or (name.endswith("_r") and "r" not in allowed_sides):
            return False
        name = name[:-2]
        col.set("this", exp.to_identifier(col.name[:-2]))
    col.set("table", None)
    return name in t_cols


def _format_table_where(
    where_sql: str,
    t_cols: set[str],
    t_idx: int = 0,
    multi: bool = False,
    *,
    allowed_sides: frozenset[str] | None = None,
) -> str:
    if not where_sql or not where_sql.strip():
        return "1=1"
    sides = (
        allowed_sides
        if allowed_sides is not None
        else (
            frozenset({"l"} if t_idx == 0 else ({"r"} if t_idx == 1 else {"l", "r"}))
            if multi
            else frozenset({"l", "r"})
        )
    )
    try:
        parsed = sqlglot.parse_one(where_sql, read="duckdb")
    except Exception:
        return where_sql
    conjs = list(parsed.flatten()) if isinstance(parsed, exp.And) else [parsed]
    kept: list[str] = []
    for c in conjs:
        c_copy = c.copy()
        if all(_rewrite_col_for_table(col, t_cols, sides) for col in c_copy.find_all(exp.Column)):
            sql_piece = c_copy.sql("duckdb")
            if sql_piece not in kept:
                kept.append(sql_piece)
    return " AND ".join(kept) if kept else "1=1"


def _combine_side_wheres(where_sql: str, t_cols: set[str], allowed_sides: frozenset[str]) -> str:
    if len(allowed_sides) <= 1:
        return _format_table_where(where_sql, t_cols, allowed_sides=allowed_sides)
    wl = _format_table_where(where_sql, t_cols, allowed_sides=frozenset({"l"}))
    wr = _format_table_where(where_sql, t_cols, allowed_sides=frozenset({"r"}))
    if wl == wr:
        return wl
    if wl == "1=1" or wr == "1=1":
        return "1=1"
    return f"(({wl}) OR ({wr}))"


def _exploded_query_sql(q: str, arr_cols: Sequence[str], all_cols: Sequence[str]) -> str:
    if not arr_cols:
        return f"({q})"
    arr_low = {c.lower() for c in arr_cols}
    proj = ", ".join(
        f"unnest({escape_identifier(c)}) AS {escape_identifier(c)}" if c.lower() in arr_low else escape_identifier(c)
        for c in all_cols
    )
    return f"(SELECT {proj} FROM ({q}))"  # noqa: S608


def _multi_link_asymmetric_sql(
    ordered: Sequence[tuple[str, str, str, str]],
    ejc: Sequence[tuple[str, str]],
    arr_cols: Sequence[str],
    all_cols: Sequence[str],
    n_largest: int,
) -> str:
    n_k = len(ejc)
    key_names = ", ".join(f"key_{k}" for k in range(n_k))
    not_null = " AND ".join(f"key_{k} IS NOT NULL" for k in range(n_k))
    l_ctes: list[str] = []
    r_ctes: list[str] = []
    both_ctes: list[str] = []
    for idx, (_, ql, qr, qb) in enumerate(ordered):
        if idx < len(ordered) - 1:
            l_base = _exploded_query_sql(ql, arr_cols, all_cols)
            l_proj = ", ".join(f"({le}) AS key_{k}" for k, (le, _) in enumerate(ejc))
            l_ctes.append(
                f"SELECT {idx} AS src_idx, {key_names}, COUNT(*)::HUGEINT AS c_l FROM (SELECT {l_proj} FROM {l_base}) WHERE {not_null} GROUP BY {key_names}"  # noqa: S608
            )
        if idx > 0:
            r_base = _exploded_query_sql(qr, arr_cols, all_cols)
            r_proj = ", ".join(f"({re_}) AS key_{k}" for k, (_, re_) in enumerate(ejc))
            r_ctes.append(
                f"SELECT {idx} AS src_idx, {key_names}, COUNT(*)::HUGEINT AS c_r FROM (SELECT {r_proj} FROM {r_base}) WHERE {not_null} GROUP BY {key_names}"  # noqa: S608
            )
        if 0 < idx < len(ordered) - 1:
            b_base = _exploded_query_sql(qb, arr_cols, all_cols)
            b_proj = ", ".join(f"({le}) AS key_{k}, ({re_}) AS rkey_{k}" for k, (le, re_) in enumerate(ejc))
            eq_both = " AND ".join(f"key_{k} = rkey_{k}" for k in range(n_k))
            both_ctes.append(
                f"SELECT {idx} AS src_idx, {key_names}, COUNT(*)::HUGEINT AS c_b FROM (SELECT {b_proj} FROM {b_base}) WHERE {not_null} AND {eq_both} GROUP BY {key_names}"  # noqa: S608
            )
    l_keys = ", ".join(f"l.key_{k} AS key_{k}" for k in range(n_k))
    c_keys = ", ".join(f"c.key_{k} AS key_{k}" for k in range(n_k))
    s_keys = ", ".join(f"s.key_{k} AS key_{k}" for k in range(n_k))
    join_lr = " AND ".join(f"l.key_{k} = r.key_{k}" for k in range(n_k))
    join_cr = " AND ".join(f"c.key_{k} = r.key_{k}" for k in range(n_k))
    join_sb = " AND ".join(f"s.key_{k} = b.key_{k}" for k in range(n_k))
    both_sql = (
        " UNION ALL ".join(both_ctes)
        if both_ctes
        else f"SELECT -1 AS src_idx, {', '.join(f'NULL AS key_{k}' for k in range(n_k))}, 0::HUGEINT AS c_b WHERE 1=0"
    )
    return (
        f"WITH l_side AS ({' UNION ALL '.join(l_ctes)}), "  # noqa: S608
        f"r_side AS ({' UNION ALL '.join(r_ctes)}), "
        f"b_side AS ({both_sql}), "
        f"pairs AS (SELECT {l_keys}, l.src_idx AS li, r.src_idx AS ri, l.c_l, r.c_r, (l.c_l * r.c_r) AS n_cmp FROM l_side l JOIN r_side r ON {join_lr} AND l.src_idx < r.src_idx), "
        f"cmp_agg AS (SELECT {key_names}, SUM(n_cmp) AS tot_cmp FROM pairs GROUP BY {key_names}), "
        f"src_l AS (SELECT {key_names}, li AS si, MAX(c_l) AS c_l FROM pairs GROUP BY {key_names}, li), "
        f"src_r AS (SELECT {key_names}, ri AS si, MAX(c_r) AS c_r FROM pairs GROUP BY {key_names}, ri), "
        f"part_src AS ("
        f"SELECT {key_names}, si, MAX(c_l) AS c_l, MAX(c_r) AS c_r FROM ("
        f"SELECT {key_names}, si, c_l, 0::HUGEINT AS c_r FROM src_l "
        f"UNION ALL SELECT {key_names}, si, 0::HUGEINT AS c_l, c_r FROM src_r"
        f") GROUP BY {key_names}, si), "
        f"src_tot AS ("
        f"SELECT {s_keys}, s.si, "
        f"CASE WHEN s.c_l > 0 AND s.c_r > 0 THEN s.c_l + s.c_r - COALESCE(b.c_b, 0::HUGEINT) ELSE s.c_l + s.c_r END AS c "
        f"FROM part_src s LEFT JOIN b_side b ON {join_sb} AND s.si = b.src_idx), "
        f"rec_agg AS (SELECT {key_names}, CAST(SUM(c) AS BIGINT) AS total_c FROM src_tot GROUP BY {key_names}) "
        f"SELECT {c_keys}, r.total_c FROM cmp_agg c JOIN rec_agg r ON {join_cr} ORDER BY c.tot_cmp DESC, r.total_c DESC LIMIT {int(n_largest)}"
    )


def _n_largest_blocks_multi_link(
    raw: Any,
    tbls: Sequence[str],
    t_desc: Mapping[str, list[tuple[str, str]]],
    union_cols: Mapping[str, tuple[str, str]],
    where_valid: str,
    engine_sql: str,
    n_largest: int,
    arrays_to_explode: Any,
) -> list[tuple[str, int]]:
    brc = create_custom_blocking_rule(engine_sql, arrays_to_explode=arrays_to_explode)
    br = brc.get_blocking_rule("duckdb")
    ejc = [(str(le), str(re_)) for le, re_ in (getattr(br, "_equi_join_conditions", None) or ())]
    if not ejc:
        return []
    inferred_arr = getattr(br, "array_columns_to_explode", None) or getattr(brc, "arrays_to_explode", None)
    arr_cols = validate_arrays_to_explode(arrays_to_explode if arrays_to_explode is not None else inferred_arr) or []
    all_cols = [cname for cname, _ in union_cols.values()]
    if any(le.strip() != re_.strip() for le, re_ in ejc):
        ordered: list[tuple[str, str, str, str]] = []
        for t in sorted(tbls):
            t_cols = {cname.lower() for cname, _ in t_desc[t]}
            proj = ", ".join(union_proj_exprs(union_cols, t_desc[t]))
            wl = _format_table_where(where_valid, t_cols, allowed_sides=frozenset({"l"}))
            wr = _format_table_where(where_valid, t_cols, allowed_sides=frozenset({"r"}))
            wb = wl if wl == wr else f"({wl}) AND ({wr})"
            qt = escape_identifier(t)
            ordered.append(
                (
                    t,
                    f"SELECT {proj} FROM {qt} WHERE {wl}",  # noqa: S608
                    f"SELECT {proj} FROM {qt} WHERE {wr}",  # noqa: S608
                    f"SELECT {proj} FROM {qt} WHERE {wb}",  # noqa: S608
                )
            )
        agg_sql = _multi_link_asymmetric_sql(ordered, ejc, arr_cols, all_cols, n_largest)
    else:
        key_names = ", ".join(f"key_{k}" for k in range(len(ejc)))
        not_null = " AND ".join(f"key_{k} IS NOT NULL" for k in range(len(ejc)))
        src_ctes: list[str] = []
        for idx, t in enumerate(tbls):
            t_cols = {cname.lower() for cname, _ in t_desc[t]}
            w_t = _combine_side_wheres(where_valid, t_cols, frozenset({"l", "r"}))
            proj = ", ".join(union_proj_exprs(union_cols, t_desc[t]))
            q = f"SELECT {proj} FROM {escape_identifier(t)} WHERE {w_t}"  # noqa: S608
            base_q = _exploded_query_sql(q, arr_cols, all_cols)
            key_exprs = ", ".join(f"({le}) AS key_{k}" for k, (le, _) in enumerate(ejc))
            src_ctes.append(
                f"SELECT {idx} AS __src_idx, {key_names}, COUNT(*)::HUGEINT AS c FROM (SELECT {key_exprs} FROM {base_q}) WHERE {not_null} GROUP BY {key_names}"  # noqa: S608
            )
        agg_sql = (
            f"WITH per_src AS ({' UNION ALL '.join(src_ctes)}) "  # noqa: S608
            f"SELECT {key_names}, CAST(SUM(c) AS BIGINT) AS total_c "
            f"FROM per_src GROUP BY {key_names} HAVING COUNT(*) >= 2 "
            f"ORDER BY ((SUM(c) * SUM(c) - SUM(c * c)) // 2) DESC, total_c DESC LIMIT {int(n_largest)}"
        )
    rows = raw.execute(agg_sql).fetchall()
    return [
        (ks, int(row[len(ejc)]))
        for row in rows
        if (ks := " - ".join(str(v) for v in row[: len(ejc)])) not in ("None", "NULL", "null", "")
    ]


def compute_splink_n_largest_blocks(
    con: object, table_name: str | Sequence[str], engine_sql: str, where_valid: str, n_keys: int, **kw: Any
) -> list[tuple[str, int]]:
    raw: Any = getattr(con, "_raw", con)
    api = DuckDBAPI(connection=raw)
    n_largest = int(kw.get("n_largest", 10))
    lt = normalize_link_mode(kw.get("link_type"), default="link_and_dedupe")
    tbls = [table_name] if isinstance(table_name, str) else list(table_name)
    t_desc = {t: describe_cols_types(raw, t) for t in tbls}
    union_cols = widened_union_cols(raw, tbls, t_desc)
    if lt in ("link", "link_only") and len(tbls) >= 3:
        return _n_largest_blocks_multi_link(
            raw, tbls, t_desc, union_cols, where_valid, engine_sql, n_largest, kw.get("arrays_to_explode")
        )
    two_link = lt in ("link", "link_only") and len(tbls) == 2
    queries: list[str] = []
    for i, t in enumerate(tbls):
        t_cols = {cname.lower() for cname, _ in t_desc[t]}
        allowed = frozenset({"l"} if i == 0 else {"r"}) if two_link else frozenset({"l", "r"})
        w_t = _combine_side_wheres(where_valid, t_cols, allowed)
        proj = union_proj_exprs(union_cols, t_desc[t])
        queries.append(f"SELECT {', '.join(proj)} FROM {escape_identifier(t)} WHERE {w_t}")  # noqa: S608
    tok = uuid.uuid4().hex[:8]
    sdfs = (
        [
            api.register(raw.sql(q), dataset_display_name=t, table_name=f"_fuse_sk_{i}_{tok}")
            for i, (t, q) in enumerate(zip(tbls, queries, strict=True))
        ]
        if two_link
        else [api.register(raw.sql(" UNION ALL ".join(queries)), table_name=f"_fuse_sk_{tok}")]
    )
    bsdf = None
    try:
        with SPLINK_BLOCKING_ANALYSIS_LOCK:
            br = create_custom_blocking_rule(engine_sql, arrays_to_explode=kw.get("arrays_to_explode"))
            bsdf = ba.n_largest_blocks(
                sdfs if two_link else sdfs[0],
                blocking_rule=br,
                link_type="link_only" if two_link else "dedupe_only",
                n_largest=n_largest,
            )
            rows = bsdf.as_record_list()
        if not rows:
            return []
        kcols = [f"key_{i}" for i in range(n_keys) if f"key_{i}" in rows[0]] or [
            k for k in rows[0] if k.startswith("key_")
        ]
        return [
            (ks, int(r["count_l"]) + int(r["count_r"]) if two_link else max(int(r["count_l"]), int(r["count_r"])))
            for r in rows
            if (ks := " - ".join(str(r[k]) for k in kcols)) not in ("None", "NULL", "null", "")
        ]
    finally:
        _c.drop_sdfs(bsdf, *sdfs, force=True)
        _c.drop_created_tables(raw, api)
