"""Splink view construction, normalization macro application, and settings loading for incremental scoring."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sqlalchemy import select

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import (
    _META_RECORD_COLS,
    _ci_get,
    _extract_uid,
    _lower_pfx,
    _qualify_uid,
    _qualify_uid_sql,
    _strip_src_pfx,
    _table_exists,
)
from fused_engine.schemas import MacroDefinition
from fused_engine.splink_layer.slt_scoring import union_proj_exprs, widened_union_cols
from fused_engine.storage.models import ModelVersion, resolve_model_version

if TYPE_CHECKING:
    import duckdb

    from fused_engine.storage.store import ProjectStore


def _is_string_sql_type(ctype: str) -> bool:
    u = ctype.strip().upper()
    return any(tok in u for tok in ("CHAR", "TEXT", "STRING"))


def _ci_record_val(row: Mapping[str, Any], col_name: str) -> Any:
    if col_name in row:
        return row[col_name]
    clow = col_name.lower()
    for k, v in row.items():
        if str(k).lower() == clow:
            return v
    if clow.endswith("__clean"):
        return _ci_record_val(row, col_name[:-7])
    return None


def _coerce_pyarrow_col(vals: list[object], ctype: str) -> list[object]:
    if _is_string_sql_type(ctype):
        return [None if v is None else str(v) for v in vals]
    types = {type(v) for v in vals if v is not None}
    if len(types) > 1 and not types <= {int, float}:
        return [None if v is None else str(v) for v in vals]
    return vals


def _load_incremental_model_settings(
    store: ProjectStore | None, cfg: Mapping[str, Any] | None, model_version: str
) -> dict[str, Any] | None:
    req_mv = str(model_version or "").strip()
    if store is not None and hasattr(store, "get_sqlite_session"):
        with contextlib.suppress(Exception), store.get_sqlite_session() as sess:
            mv = resolve_model_version(sess, req_mv or None, fallback_active=not req_mv)
            if mv is not None and mv.settings_json.get("comparisons"):
                return {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}
            if mv is None and req_mv and sess.scalar(select(ModelVersion.version).limit(1)) is not None:
                return None
    if cfg and cfg.get("comparisons"):
        return {
            "comparisons": list(cfg["comparisons"]),
            "blocking_rules_to_generate_predictions": list(cfg.get("blocking") or []),
        }
    return None


def _resolve_incremental_link_type(
    settings: Mapping[str, Any] | None, cfg: Mapping[str, Any] | None, *, is_ms: bool, n_tables: int
) -> str:
    if not is_ms and n_tables <= 1:
        return "dedupe_only"
    raw_lt = (settings or {}).get("link_type") or (cfg or {}).get("link_mode")
    if isinstance(raw_lt, str) and raw_lt.strip():
        norm = su.normalize_link_mode(raw_lt, default="link_and_dedupe")
        if norm == "link":
            return "link_only"
        if norm in ("dedupe", "dedupe_only"):
            return "link_and_dedupe" if is_ms else "dedupe_only"
        if norm in ("link_only", "link_and_dedupe"):
            return norm
    return su.resolve_link_type(dict(cfg or {}), max(2, n_tables)) if is_ms else "dedupe_only"


def _src_col_fallback_expr(cname: str, ctype: str, s_lmap: Mapping[str, tuple[str, str]], alias: str) -> str:
    clow = cname.lower()
    hit = s_lmap.get(clow) or (s_lmap.get(clow[:-7]) if clow.endswith("__clean") else None)
    qc = su.escape_identifier(cname)
    if hit is None:
        return f"NULL::{ctype} AS {qc}"
    raw_c, raw_t = hit
    qraw = f"{alias}.{su.escape_identifier(raw_c)}"
    if raw_t.strip().upper() != ctype.strip().upper():
        return f"TRY_CAST({qraw} AS {ctype}) AS {qc}"
    return f"{qraw} AS {qc}"


def _select_applicable_macros(
    cfg: Mapping[str, Any] | None, rcols: Sequence[str], unscored: Sequence[dict[str, Any]]
) -> list[MacroDefinition]:
    raw_macros = cfg.get("macros") if isinstance(cfg, Mapping) else None
    if not isinstance(raw_macros, list) or not raw_macros:
        return []
    from fused_engine.normalize import MacroCompiler

    parsed: list[MacroDefinition] = []
    for m in raw_macros:
        with contextlib.suppress(Exception):
            parsed.append(m if isinstance(m, MacroDefinition) else MacroDefinition.model_validate(m))
    populated_low = {str(k).lower() for r in unscored for k, v in r.items() if v is not None}
    avail = set(rcols)
    eff: list[MacroDefinition] = []
    for m in MacroCompiler.sort_macros_topologically(parsed):
        if (
            m.output_column.lower() != m.input_column.lower()
            and m.output_column.lower() in populated_low
            and m.input_column not in avail
        ):
            continue
        if m.input_column in avail:
            eff.append(m)
            avail.add(m.output_column)
    return eff


def _compile_src_stem_macros(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore | None,
    cfg: Mapping[str, Any] | None,
    src_stem: str,
    rcols: Sequence[str],
    target_tbl: str,
    unscored: Sequence[dict[str, Any]] = (),
) -> bool:
    eff_macros = _select_applicable_macros(cfg, rcols, unscored)
    if not eff_macros:
        return False
    from fused_engine.libraries import SynonymStore
    from fused_engine.normalize import materialize_table_macros

    syn = SynonymStore(store) if (store is not None and hasattr(store, "project_dir")) else None
    materialize_table_macros(con, src_stem, eff_macros, list(rcols), syn, target_table=target_tbl)
    return True


def _maybe_normalize_existing_src_tbl(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore | None,
    cfg: Mapping[str, Any] | None,
    tbl: str,
    idx: int,
    tok: str,
    created_tbls: list[str],
) -> str:
    if not tbl.lower().startswith("src_"):
        return tbl
    rcols = [c for c in su.describe_cols(con, tbl) if c != "__row"]
    norm_tmp = f"_fused_inc_exn_{idx}_{tok}"
    if rcols and _compile_src_stem_macros(con, store, cfg, tbl[4:], rcols, norm_tmp):
        created_tbls.append(norm_tmp)
        return norm_tmp
    return tbl


def _unshadowed_src_select_sql(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore | None,
    norm_tbl: str,
    norm_uid: str,
    canon_src: str,
    union_cols: Mapping[str, tuple[str, str]],
    cfg: Mapping[str, Any] | None,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    uid_col: str,
    tok: str,
    idx: int,
    created_tbls: list[str],
) -> str | None:
    if not norm_tbl.lower().startswith("norm_") or not _table_exists(con, src_tbl := f"src_{norm_tbl[5:]}"):
        return None
    s_uid = su.resolve_unique_id_col(con, src_tbl, cfg=cfg, source_name=canon_src)
    q_src, q_norm = su.escape_identifier(src_tbl), su.escape_identifier(norm_tbl)
    anti_pred = (
        f"CAST(s.{su.escape_identifier(s_uid)} AS VARCHAR) = CAST(n.{su.escape_identifier(norm_uid)} AS VARCHAR)"
    )
    if con.execute(f"SELECT 1 FROM {q_src} s ANTI JOIN {q_norm} n ON {anti_pred} LIMIT 1").fetchone() is None:  # noqa: S608
        return None
    s_cols_types = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {q_src}").fetchall()]
    rcols = [c for c, _ in s_cols_types if c != "__row"]
    unsh_stem = f"_fused_inc_unsh_{idx}_{tok}"
    unsh_src = f"src_{unsh_stem}"
    unsh_norm = f"norm_{unsh_stem}"
    raw_sel = ", ".join(f"s.{su.escape_identifier(c)}" for c in rcols)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(unsh_src)} AS SELECT {raw_sel} FROM {q_src} s ANTI JOIN {q_norm} n ON {anti_pred}"  # noqa: S608
    )
    created_tbls.append(unsh_src)
    read_tbl = unsh_src
    if rcols and _compile_src_stem_macros(con, store, cfg, unsh_stem, rcols, unsh_norm):
        created_tbls.append(unsh_norm)
        read_tbl = unsh_norm
        s_cols_types = [
            (str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {su.escape_identifier(read_tbl)}").fetchall()
        ]
    s_lmap = {c.lower(): (c, ct) for c, ct in s_cols_types}
    q_suid = f"s.{su.escape_identifier(s_uid)}"
    uid_expr = _qualify_uid_sql(q_suid, su.sql_str(canon_src), src_canon_map) if is_ms else f"CAST({q_suid} AS VARCHAR)"
    src_expr = (
        f"COALESCE(NULLIF(TRIM(CAST(s.source_dataset AS VARCHAR)), ''), {su.sql_str(canon_src)})"
        if "source_dataset" in s_lmap
        else su.sql_str(canon_src)
    )
    projs = [
        f"{uid_expr} AS {su.escape_identifier(uid_col)}",
        f"{src_expr} AS source_dataset",
        *(_src_col_fallback_expr(cname, ctype, s_lmap, "s") for cname, ctype in union_cols.values()),
    ]
    return f"SELECT {', '.join(projs)} FROM {su.escape_identifier(read_tbl)} s"  # noqa: S608


def _build_existing_splink_views(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore | None,
    ent_tbls: Sequence[str],
    cfg: Mapping[str, Any] | None,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    uid_col: str,
    tok: str,
) -> tuple[dict[str, str], dict[str, tuple[str, str]], list[str], list[str]]:
    valid_tbls = [t for t in ent_tbls if _table_exists(con, t)]
    if not valid_tbls:
        return {}, {}, [], []
    tbl_src_map = {t.lower(): s for s, t in su.resolve_input_tables(con, cfg).items()} if cfg else {}
    attr_desc: dict[str, list[tuple[str, str]]] = {}
    meta_by_tbl: dict[str, tuple[str, str, str, set[str]]] = {}
    created_tbls: list[str] = []
    eff_tbls: list[str] = []
    for idx, orig_tbl in enumerate(valid_tbls):
        raw_src = _strip_src_pfx(tbl_src_map.get(orig_tbl.lower(), orig_tbl))
        canon_src = src_canon_map.get(raw_src.lower(), raw_src)
        tbl = _maybe_normalize_existing_src_tbl(con, store, cfg, orig_tbl, idx, tok, created_tbls)
        eff_tbls.append(tbl)
        tbl_uid = su.resolve_unique_id_col(con, tbl, cfg=cfg, source_name=canon_src)
        cols_types = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {su.escape_identifier(tbl)}").fetchall()]
        attr_desc[tbl] = [
            (c, ct) for c, ct in cols_types if c.lower() not in _META_RECORD_COLS and c.lower() != tbl_uid.lower()
        ]
        meta_by_tbl[tbl] = (orig_tbl, canon_src, tbl_uid, {c.lower() for c, _ in cols_types})
    union_cols = widened_union_cols(con, eff_tbls, attr_desc)
    views: dict[str, str] = {}
    created: list[str] = []
    q_uid_out = su.escape_identifier(uid_col)
    for idx, tbl in enumerate(eff_tbls):
        orig_tbl, canon_src, tbl_uid, cset = meta_by_tbl[tbl]
        q_tuid = su.escape_identifier(tbl_uid)
        uid_expr = (
            _qualify_uid_sql(q_tuid, su.sql_str(canon_src), src_canon_map) if is_ms else f"CAST({q_tuid} AS VARCHAR)"
        )
        src_expr = (
            f"COALESCE(NULLIF(TRIM(CAST(source_dataset AS VARCHAR)), ''), {su.sql_str(canon_src)})"
            if "source_dataset" in cset
            else su.sql_str(canon_src)
        )
        projs = [
            f"{uid_expr} AS {q_uid_out}",
            f"{src_expr} AS source_dataset",
            *union_proj_exprs(union_cols, attr_desc[tbl]),
        ]
        base_sql = f"SELECT {', '.join(projs)} FROM {su.escape_identifier(tbl)}"  # noqa: S608
        if extra_sql := _unshadowed_src_select_sql(
            con,
            store,
            orig_tbl,
            tbl_uid,
            canon_src,
            union_cols,
            cfg,
            src_canon_map,
            is_ms=is_ms,
            uid_col=uid_col,
            tok=tok,
            idx=idx,
            created_tbls=created_tbls,
        ):
            base_sql = f"{base_sql} UNION ALL {extra_sql}"
        vn = f"_fused_inc_ex_{idx}_{tok}"
        con.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(vn)} AS {base_sql}")
        views[canon_src if canon_src not in views else f"{canon_src}_{idx}"] = vn
        created.append(vn)
    if not is_ms and len(views) > 1:
        union_vn = f"_fused_inc_ex_all_{tok}"
        union_sql = " UNION ALL ".join(su.project_select_sql(con, vn) for vn in created)
        con.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(union_vn)} AS {union_sql}")
        created.append(union_vn)
        views = {"existing": union_vn}
    return views, union_cols, created, created_tbls


def _raw_unscored_attr_names(unscored: Sequence[dict[str, Any]], uid_col: str) -> list[str]:
    reserved = {uid_col.lower(), "source_dataset"}
    names: dict[str, str] = {}
    for rec in unscored:
        for k in rec:
            ks = str(k)
            if ks.lower() not in reserved and ks.lower() not in names:
                names[ks.lower()] = ks
    return list(names.values())


def _materialize_new_base_table(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore | None,
    cfg: Mapping[str, Any] | None,
    unscored: Sequence[dict[str, Any]],
    *,
    uid_col: str,
    qual_u_list: list[str],
    src_list: list[str],
    tok: str,
) -> tuple[str, str, list[str]]:
    raw_attr_cols = _raw_unscored_attr_names(unscored, uid_col)
    pdata: dict[str, list[Any]] = {uid_col: qual_u_list, "source_dataset": src_list}
    for cname in raw_attr_cols:
        pdata[cname] = _coerce_pyarrow_col([_ci_record_val(r, cname) for r in unscored], "")
    raw_arrow = f"_fused_inc_new_raw_{tok}"
    src_stem = f"_fused_inc_d_{tok}"
    src_tbl = f"src_{src_stem}"
    norm_tbl = f"norm_{src_stem}"
    con.register(raw_arrow, pa.Table.from_pydict(pdata))
    rcols = [uid_col, "source_dataset", *raw_attr_cols]
    col_sql = ", ".join(su.escape_identifier(c) for c in rcols)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(src_tbl)} AS SELECT {col_sql} FROM {su.escape_identifier(raw_arrow)}"  # noqa: S608
    )
    created_tbls = [src_tbl]
    if _compile_src_stem_macros(con, store, cfg, src_stem, rcols, norm_tbl, unscored):
        created_tbls.append(norm_tbl)
        return norm_tbl, raw_arrow, created_tbls
    return src_tbl, raw_arrow, created_tbls


def _build_new_splink_view(
    con: duckdb.DuckDBPyConnection,
    unscored: Sequence[dict[str, Any]],
    union_cols: Mapping[str, tuple[str, str]],
    *,
    store: ProjectStore | None = None,
    cfg: Mapping[str, Any] | None = None,
    uid_col: str,
    eff_uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    is_ms: bool,
    tok: str,
) -> tuple[str, str, dict[str, str], dict[str, tuple[str, str]], list[str]]:
    qual_u_list, src_list = list[str](), list[str]()
    q_to_raw: dict[str, str] = {}
    for rec in unscored:
        raw_u = (
            str(u)
            if (u := _extract_uid(rec, eff_uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map))
            is not None
            else ""
        )
        rec_src = _ci_get(rec, "source_dataset")
        qual_u = _qualify_uid(raw_u, rec_src, is_ms, src_canon_map) if raw_u else ""
        src_raw = _strip_src_pfx(str(rec_src).strip()) if rec_src is not None and str(rec_src).strip() else ""
        canon_s = src_canon_map.get(src_raw.lower(), src_raw) if src_raw else "delta"
        qual_u_list.append(qual_u)
        src_list.append(canon_s)
        if qual_u:
            q_to_raw[qual_u] = raw_u
            q_to_raw[_lower_pfx(qual_u, is_ms=is_ms, source_canon_map=src_canon_map)] = raw_u
    base_tbl, raw_name, created_tbls = _materialize_new_base_table(
        con, store, cfg, unscored, uid_col=uid_col, qual_u_list=qual_u_list, src_list=src_list, tok=tok
    )
    b_desc = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {su.escape_identifier(base_tbl)}").fetchall()]
    b_lmap = {c.lower(): (c, ct if ct.strip().upper() != "SQLNULL" else "VARCHAR") for c, ct in b_desc}
    eff_union = dict(union_cols)
    if not eff_union:
        skip = _META_RECORD_COLS | {uid_col.lower(), *(u.lower() for u in eff_uid_cols)}
        eff_union = {c.lower(): (c, ct) for c, ct in b_lmap.values() if c.lower() not in skip}
    projs = [
        f"n.{su.escape_identifier(uid_col)}",
        "n.source_dataset",
        *(_src_col_fallback_expr(cname, ctype, b_lmap, "n") for cname, ctype in eff_union.values()),
    ]
    view_name = f"_fused_inc_new_{tok}"
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(view_name)} AS SELECT {', '.join(projs)} FROM {su.escape_identifier(base_tbl)} n"  # noqa: S608
    )
    return view_name, raw_name, q_to_raw, eff_union, created_tbls
