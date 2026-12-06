"""Incremental Splink scoring, existing/overlay edge lookup, and O(1) edge bucket indexing."""

from __future__ import annotations

import contextlib
import math
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pyarrow as pa
import splink.blocking_rule_library as brl
import splink.comparison_library as cl
from sqlalchemy import select

from fused_engine import sqlutil as su
from fused_engine.schemas import MacroDefinition
from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import drop_temp_views, union_proj_exprs, widened_union_cols
from fused_engine.storage.models import ModelVersion, resolve_model_version

from .incremental_common import (
    _META_RECORD_COLS,
    _bare_from_qualified,
    _bridge_src_and_bare_uid,
    _ci_get,
    _configured_source_uid_map,
    _configured_uid_cols,
    _discover_existing_entity_tables,
    _effective_source_canon_map,
    _extract_uid,
    _lower_pfx,
    _normalize_uid_col_sql,
    _qualify_uid,
    _qualify_uid_sql,
    _resolved_target_uid,
    _strip_src_pfx,
    _table_exists,
    _uid_cmp_key,
)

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


def _build_fallback_splink_settings(
    union_cols: Mapping[str, tuple[str, str]], unscored: Sequence[dict[str, Any]], *, link_type: str, uid_col: str
) -> dict[str, Any]:
    col_set = set(union_cols)
    active = [
        (cname, ctype)
        for clow, (cname, ctype) in union_cols.items()
        if not (clow.endswith("__clean") and clow.removesuffix("__clean") in col_set)
        and any(_ci_record_val(r, cname) is not None and str(_ci_record_val(r, cname)).strip() != "" for r in unscored)
    ]
    comps: list[dict[str, Any]] = []
    brs: list[Any] = []
    for cname, ctype in active:
        q = su.escape_identifier(cname)
        if _is_string_sql_type(ctype):
            cmp_obj: Any = cl.JaroWinklerAtThresholds(cname, [0.88]).get_comparison("duckdb")
            comps.append(cast("dict[str, Any]", cmp_obj.as_dict()))
            brs.append(
                brl.CustomRule(
                    f"substr(LOWER(NULLIF(TRIM(CAST(l.{q} AS VARCHAR)), '')), 1, 3) = substr(LOWER(NULLIF(TRIM(CAST(r.{q} AS VARCHAR)), '')), 1, 3)"
                )
            )
        else:
            cmp_obj_ex: Any = cl.ExactMatch(cname).get_comparison("duckdb")
            comps.append(cast("dict[str, Any]", cmp_obj_ex.as_dict()))
            brs.append(brl.block_on(cname))
    return {
        "link_type": link_type,
        "unique_id_column_name": uid_col,
        "probability_two_random_records_match": 0.01,
        "comparisons": comps,
        "blocking_rules_to_generate_predictions": brs,
        "retain_matching_columns": False,
        "retain_intermediate_calculation_columns": False,
    }


def _create_inc_tf_temp_table(
    con: duckdb.DuckDBPyConnection, ex_views: Mapping[str, str], col: str, tf_view: str, tmp_tf: str
) -> bool:
    sources = [v for v in ex_views.values() if col.lower() in {c.lower() for c in su.describe_cols(con, v)}]
    if not sources:
        return False
    qc = su.escape_identifier(col)
    union_q = " UNION ALL ".join(f"SELECT {qc} FROM {su.escape_identifier(v)}" for v in sources)  # noqa: S608
    tf_sql = f"SELECT {qc}, CAST(COUNT(*) AS DOUBLE) / NULLIF(CAST(SUM(COUNT(*)) OVER () AS DOUBLE), 0.0) AS {su.escape_identifier(tf_view)} FROM ({union_q}) WHERE {qc} IS NOT NULL GROUP BY {qc}"  # noqa: S608
    con.execute(f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(tmp_tf)} AS {tf_sql}")
    return True


def _ensure_incremental_tf_lookups(
    con: duckdb.DuckDBPyConnection,
    linker: Any,
    ex_views: Mapping[str, str],
    tf_sdfs: list[Any],
    temp_tf_tbls: list[str],
) -> None:
    from . import incremental as _inc_mod

    create_tf_fn = getattr(_inc_mod, "_create_inc_tf_temp_table", _create_inc_tf_temp_table)
    for raw_col in _c.linker_tf_column_names(linker):
        col = su.unquote_identifier(raw_col)
        if not su.SAFE_IDENTIFIER_REGEX.match(col):
            continue
        tf_view = f"tf_{col}"
        tmp_tf = f"_fused_inc_tf_{col}"
        if _table_exists(con, tf_view):
            tf_sdfs.append(_c.register_linker_tf_lookup(linker, con, tf_view, col))
        elif _table_exists(con, tmp_tf):
            tf_sdfs.append(_c.register_linker_tf_lookup(linker, con, tmp_tf, col))
        elif ex_views and create_tf_fn(con, ex_views, col, tf_view, tmp_tf):
            temp_tf_tbls.append(tmp_tf)
            tf_sdfs.append(_c.register_linker_tf_lookup(linker, con, tmp_tf, col))


def _owner_edge_index(
    edges_by_uid: dict[str, list[dict[str, Any]]],
    owner_uid: str,
    src_canon_map: Mapping[str, str],
    *,
    use_cmp: bool,
    is_ms: bool,
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    bucket = edges_by_uid.setdefault(owner_uid, [])
    if edge_idx is not None and owner_uid in edge_idx and len(edge_idx[owner_uid]) == len(bucket):
        return bucket, edge_idx[owner_uid]
    omap = {
        (_lower_pfx(ct, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else ct): it
        for it in bucket
        for ct in (str(it.get("target_uid") or ""),)
    }
    if edge_idx is not None:
        edge_idx[owner_uid] = omap
    return bucket, omap


def _upsert_edge_link(
    edges_by_uid: dict[str, list[dict[str, Any]]],
    owner_uid: str,
    target_uid: str,
    mw_f: float,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    keep_max: bool = False,
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    use_cmp = is_ms or bool(src_canon_map)
    t_cmp = _lower_pfx(target_uid, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else target_uid
    bucket, omap = _owner_edge_index(
        edges_by_uid, owner_uid, src_canon_map, use_cmp=use_cmp, is_ms=is_ms, edge_idx=edge_idx
    )
    if (item := omap.get(t_cmp)) is not None:
        prev = float(raw_p) if (raw_p := item.get("match_weight")) is not None else mw_f
        item["match_weight"] = max(prev, mw_f) if keep_max else mw_f
        return
    new_item: dict[str, Any] = {"target_uid": target_uid, "match_weight": mw_f}
    bucket.append(new_item)
    omap[t_cmp] = new_item


def _record_pair_in_edges_by_uid(
    edges_by_uid: dict[str, list[dict[str, Any]]],
    q_to_raw: Mapping[str, str],
    ul: str,
    ul_cmp: str,
    ur: str,
    ur_cmp: str,
    mw_f: float,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    within: bool,
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    if within:
        _upsert_edge_link(
            edges_by_uid,
            q_to_raw.get(ur_cmp, q_to_raw.get(ur, ur)),
            ul,
            mw_f,
            src_canon_map,
            is_ms=is_ms,
            keep_max=True,
            edge_idx=edge_idx,
        )
        _upsert_edge_link(
            edges_by_uid,
            q_to_raw.get(ul_cmp, q_to_raw.get(ul, ul)),
            ur,
            mw_f,
            src_canon_map,
            is_ms=is_ms,
            keep_max=True,
            edge_idx=edge_idx,
        )
        return
    r_new = ur_cmp in q_to_raw or ur in q_to_raw
    l_new = ul_cmp in q_to_raw or ul in q_to_raw
    if r_new or not l_new:
        _upsert_edge_link(
            edges_by_uid,
            q_to_raw.get(ur_cmp, q_to_raw.get(ur, ur)),
            ul,
            mw_f,
            src_canon_map,
            is_ms=is_ms,
            keep_max=True,
            edge_idx=edge_idx,
        )
    elif l_new:
        _upsert_edge_link(
            edges_by_uid,
            q_to_raw.get(ul_cmp, q_to_raw.get(ul, ul)),
            ur,
            mw_f,
            src_canon_map,
            is_ms=is_ms,
            keep_max=True,
            edge_idx=edge_idx,
        )


def _fetch_sdf_edge_rows(con: duckdb.DuckDBPyConnection, sdf: Any, uid_col: str) -> list[tuple[Any, ...]]:
    if sdf is None:
        return []
    pt = su.escape_identifier(sdf.physical_name)
    cols = {c.lower(): c for c in su.describe_cols(con, sdf.physical_name)}
    ul_c = cols.get(f"{uid_col.lower()}_l") or cols.get("unique_id_l")
    ur_c = cols.get(f"{uid_col.lower()}_r") or cols.get("unique_id_r")
    if not ul_c or not ur_c:
        return []
    sl_c, sr_c, mp_c = cols.get("source_dataset_l"), cols.get("source_dataset_r"), cols.get("match_probability")
    sl_sql = f"CAST({su.escape_identifier(sl_c)} AS VARCHAR)" if sl_c else "NULL::VARCHAR"
    sr_sql = f"CAST({su.escape_identifier(sr_c)} AS VARCHAR)" if sr_c else "NULL::VARCHAR"
    mp_sql = f"CAST({su.escape_identifier(mp_c)} AS DOUBLE)" if mp_c else "NULL::DOUBLE"
    return con.execute(
        f"SELECT CAST({su.escape_identifier(ul_c)} AS VARCHAR), CAST({su.escape_identifier(ur_c)} AS VARCHAR), {sl_sql}, {sr_sql}, COALESCE(match_weight, 0.0)::DOUBLE, {mp_sql} FROM {pt}"  # noqa: S608
    ).fetchall()


def _canon_sdf_src(raw_src: Any, src_canon_map: Mapping[str, str], default_src: str) -> str:
    s = _strip_src_pfx(str(raw_src).strip()) if raw_src is not None and str(raw_src).strip() else default_src
    return src_canon_map.get(s.lower(), s)


def _is_stale_batch_self_cross_pair(
    within: bool, ul: str, ul_cmp: str, ur: str, ur_cmp: str, q_to_raw: Mapping[str, str]
) -> bool:
    if within:
        return False
    return (ul_cmp in q_to_raw or ul in q_to_raw) and (ur_cmp in q_to_raw or ur in q_to_raw)


def _record_scored_sdf_edges(
    con: duckdb.DuckDBPyConnection,
    sdf: Any,
    *,
    uid_col: str,
    is_ms: bool,
    is_link_only: bool = False,
    src_canon_map: Mapping[str, str],
    q_to_raw: Mapping[str, str],
    edges_by_uid: dict[str, list[dict[str, Any]]],
    within: bool,
    persisted_rows: list[tuple[str, str, str, str, str, str, float, float]],
    default_src: str = "default",
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    for ul_raw, ur_raw, sl_raw, sr_raw, mw, mp in _fetch_sdf_edge_rows(con, sdf, uid_col):
        sl_can = _canon_sdf_src(sl_raw, src_canon_map, default_src)
        sr_can = _canon_sdf_src(sr_raw, src_canon_map, default_src)
        ul = _qualify_uid(str(ul_raw), sl_can, is_ms, src_canon_map) if is_ms else str(ul_raw)
        ur = _qualify_uid(str(ur_raw), sr_can, is_ms, src_canon_map) if is_ms else str(ur_raw)
        ul_cmp = _lower_pfx(ul, is_ms=is_ms, source_canon_map=src_canon_map) if is_ms else ul
        ur_cmp = _lower_pfx(ur, is_ms=is_ms, source_canon_map=src_canon_map) if is_ms else ur
        if (
            ul_cmp == ur_cmp
            or (is_link_only and sl_can.lower() == sr_can.lower())
            or _is_stale_batch_self_cross_pair(within, ul, ul_cmp, ur, ur_cmp, q_to_raw)
        ):
            continue
        mw_f = float(mw or 0.0)
        mp_f = float(mp) if mp is not None else 1.0 / (1.0 + math.pow(2.0, -mw_f))
        persisted_rows.append(
            (
                sl_can,
                _bare_from_qualified(ul, sl_can, str(ul_raw), is_ms=is_ms),
                ul,
                sr_can,
                _bare_from_qualified(ur, sr_can, str(ur_raw), is_ms=is_ms),
                ur,
                mw_f,
                mp_f,
            )
        )
        _record_pair_in_edges_by_uid(
            edges_by_uid,
            q_to_raw,
            ul,
            ul_cmp,
            ur,
            ur_cmp,
            mw_f,
            src_canon_map,
            is_ms=is_ms,
            within=within,
            edge_idx=edge_idx,
        )


def _prepare_linker_settings(
    loaded: dict[str, Any] | None,
    union_cols: Mapping[str, tuple[str, str]],
    unscored: Sequence[dict[str, Any]],
    cfg: Mapping[str, Any] | None,
    *,
    is_ms: bool,
    n_ex: int,
    uid_col: str,
) -> dict[str, Any] | None:
    eff_lt = _resolve_incremental_link_type(loaded, cfg, is_ms=is_ms, n_tables=n_ex)
    if loaded is None:
        fb = _build_fallback_splink_settings(union_cols, unscored, link_type=eff_lt, uid_col=uid_col)
        return fb if fb["comparisons"] else None
    brs = list(loaded.get("blocking_rules_to_generate_predictions") or ()) or list((cfg or {}).get("blocking") or ())
    if not brs:
        col_set = set(union_cols)
        brs = [
            brl.block_on(cname)
            for clow, (cname, _) in union_cols.items()
            if not (clow.endswith("__clean") and clow.removesuffix("__clean") in col_set)
        ][:5]
    return {
        **loaded,
        "link_type": eff_lt,
        "unique_id_column_name": uid_col,
        "blocking_rules_to_generate_predictions": brs,
        "retain_matching_columns": False,
        "retain_intermediate_calculation_columns": False,
    }


def _block_and_score_prior_inc(
    con: duckdb.DuckDBPyConnection,
    eff_lnk: Any,
    inputs: Mapping[str, str],
    sdict: Mapping[str, Any],
    l_tbl: str,
    r_tbl: str,
    uc: str,
    mw: float,
    mp: float,
    *,
    between: bool,
    link_only: bool,
) -> Any:
    base = {k: v for k, v in sdict.items() if k != "source_dataset_column_name"}
    sc_extra = (
        {"link_type": "link_only", "source_dataset_column_name": "__fuse_inc_src"}
        if between
        else {"link_type": "dedupe_only"}
    )
    lnk = create_splink_linker(con, inputs, {**base, **sc_extra}, validate_settings=False)
    bdf: Any = None
    try:
        bdf = lnk.inference.compute_blocked_pairs_for_predict_chunk((1, 1), (1, 1))
        q_uc, b_q, l_q, r_q = (
            su.escape_identifier(uc),
            su.escape_identifier(bdf.physical_name),
            su.escape_identifier(l_tbl),
            su.escape_identifier(r_tbl),
        )
        sl_e = (
            "l.source_dataset"
            if "source_dataset" in {c.lower() for c in su.describe_cols(con, l_tbl)}
            else "NULL::VARCHAR"
        )
        sr_e = (
            "r.source_dataset"
            if "source_dataset" in {c.lower() for c in su.describe_cols(con, r_tbl)}
            else "NULL::VARCHAR"
        )
        jl = f"concat('a_ex-__-', CAST(l.{q_uc} AS VARCHAR))" if between else f"CAST(l.{q_uc} AS VARCHAR)"
        jr = f"concat('b_delta-__-', CAST(r.{q_uc} AS VARCHAR))" if between else f"CAST(r.{q_uc} AS VARCHAR)"
        where_s = (
            f" WHERE COALESCE(CAST({sl_e} AS VARCHAR), '') != COALESCE(CAST({sr_e} AS VARCHAR), '')"
            if link_only
            else ""
        )
        pt = f"__splink__inc_pr_{uuid.uuid4().hex[:8]}"
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(pt)} AS "  # noqa: S608
            f"SELECT CAST({mw} AS DOUBLE) AS match_weight, CAST({mp} AS DOUBLE) AS match_probability, "
            f"l.{q_uc} AS {su.escape_identifier(f'{uc}_l')}, r.{q_uc} AS {su.escape_identifier(f'{uc}_r')}, "
            f"{sl_e} AS source_dataset_l, {sr_e} AS source_dataset_r, b.match_key "
            f"FROM {b_q} b JOIN {l_q} l ON {jl} = CAST(b.join_key_l AS VARCHAR) JOIN {r_q} r ON {jr} = CAST(b.join_key_r AS VARCHAR){where_s}"
        )
        if isinstance(ct := getattr(eff_lnk._db_api, "_created_tables", None), set):
            ct.add(pt)
        return eff_lnk._table_to_splink_dataframe("__splink__df_predict", pt)
    finally:
        _c.drop_sdfs(bdf, *(getattr(lnk, "_input_tables_dict", None) or {}).values(), force=True, evict_linker=lnk)
        _c.drop_created_tables(con, lnk)


def _run_prior_only_incremental_predict(
    eff_lnk: Any, ex_sdfs: list[Any], new_sdf: Any, n_unscored: int, threshold_weight: float | None
) -> tuple[Any, Any]:
    mw, mp = _c.linker_prior_mw_mp(eff_lnk)
    if (threshold_weight is not None and mw < threshold_weight) or (con := _c.get_linker_duckdb_con(eff_lnk)) is None:
        return None, None
    sdict = {k: v for k, v in _c.linker_settings_dict(eff_lnk).items() if not str(k).startswith("__fuse_")}
    uc, link_only = str(sdict.get("unique_id_column_name") or "unique_id"), sdict.get("link_type") == "link_only"
    within_sdf = (
        _block_and_score_prior_inc(
            con,
            eff_lnk,
            {"delta": new_sdf.physical_name},
            sdict,
            new_sdf.physical_name,
            new_sdf.physical_name,
            uc,
            mw,
            mp,
            between=False,
            link_only=link_only,
        )
        if n_unscored >= 2
        else None
    )
    between_sdf: Any = None
    if ex_sdfs:
        ex_tmp = f"_fused_inc_expr_{uuid.uuid4().hex[:8]}"
        try:
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(ex_tmp)} AS {' UNION ALL '.join(su.project_select_sql(con, s.physical_name) for s in ex_sdfs)}"
            )
            between_sdf = _block_and_score_prior_inc(
                con,
                eff_lnk,
                {"a_ex": ex_tmp, "b_delta": new_sdf.physical_name},
                sdict,
                ex_tmp,
                new_sdf.physical_name,
                uc,
                mw,
                mp,
                between=True,
                link_only=link_only,
            )
        finally:
            drop_temp_views(con, [ex_tmp])
    return within_sdf, between_sdf


def _run_splink_predict_calls(
    linker: Any, ex_views: Mapping[str, str], new_sdf: Any, n_unscored: int, threshold_weight: float | None
) -> tuple[Any, Any]:
    eff_lnk = _c.clone_linker_with_settings(
        linker, retain_matching_columns=False, retain_intermediate_calculation_columns=False
    )
    ex_sdfs = list((getattr(eff_lnk, "_input_tables_dict", None) or {}).values()) if ex_views else []
    if not _c.linker_has_comparisons(eff_lnk):
        return _run_prior_only_incremental_predict(eff_lnk, ex_sdfs, new_sdf, n_unscored, threshold_weight)
    within_sdf: Any = None
    between_sdf: Any = None
    if n_unscored >= 2:
        within_sdf = eff_lnk.inference.predict_within(
            new_sdf, threshold_match_weight=threshold_weight, warning_mode="never"
        )
    if ex_sdfs:
        ex_arg: Any = ex_sdfs[0] if len(ex_sdfs) == 1 else ex_sdfs
        between_sdf = eff_lnk.inference.predict_between(
            ex_arg, new_sdf, threshold_match_weight=threshold_weight, warning_mode="never"
        )
    return within_sdf, between_sdf


def _score_unscored_with_splink(
    con: duckdb.DuckDBPyConnection,
    unscored: Sequence[dict[str, Any]],
    ent_tbls: Sequence[str],
    edges_by_uid: dict[str, list[dict[str, Any]]],
    *,
    store: ProjectStore | None,
    cfg: Mapping[str, Any] | None,
    threshold_weight: float,
    model_version: str,
    is_ms: bool,
    uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    evaluated_raw_out: set[str] | None = None,
    keep_tf_tables: bool = False,
    keep_subthreshold: bool = False,
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> list[tuple[str, str, str, str, str, str, float, float]]:
    persisted_rows: list[tuple[str, str, str, str, str, str, float, float]] = []
    if not unscored or (not ent_tbls and len(unscored) < 2):
        return persisted_rows
    eff_idx = edge_idx if edge_idx is not None else {}
    tok = uuid.uuid4().hex[:8]
    loaded = _load_incremental_model_settings(store, cfg, model_version)
    uid_col = str((loaded or {}).get("unique_id_column_name") or "unique_id")
    temp_views, temp_tf_tbls, tf_sdfs, created_new_tbls, created_ex_tbls = (
        list[str](),
        list[str](),
        list[Any](),
        list[str](),
        list[str](),
    )
    raw_new_name: str | None = None
    linker: Any = None
    new_sdf: Any = None
    within_sdf: Any = None
    between_sdf: Any = None
    try:
        ex_views, union_cols, created_ex, created_ex_tbls = _build_existing_splink_views(
            con, store, ent_tbls, cfg, src_canon_map, is_ms=is_ms, uid_col=uid_col, tok=tok
        )
        temp_views.extend(created_ex)
        new_view, raw_new_name, q_to_raw, union_cols, created_new_tbls = _build_new_splink_view(
            con,
            unscored,
            union_cols,
            store=store,
            cfg=cfg,
            uid_col=uid_col,
            eff_uid_cols=uid_cols,
            src_uid_map=src_uid_map,
            src_canon_map=src_canon_map,
            is_ms=is_ms,
            tok=tok,
        )
        temp_views.append(new_view)
        if (
            settings := _prepare_linker_settings(
                loaded, union_cols, unscored, cfg, is_ms=is_ms, n_ex=len(ex_views), uid_col=uid_col
            )
        ) is None:
            return persisted_rows
        s_link_only = settings.get("link_type") == "link_only"
        temp_dir = (
            store.temp_dir
            if (store is not None and not getattr(store, "in_memory", True))
            else Path(tempfile.gettempdir())
        )
        linker = create_splink_linker(
            con, ex_views or {"delta": new_view}, settings, temp_dir=temp_dir, validate_settings=False
        )
        _ensure_incremental_tf_lookups(con, linker, ex_views, tf_sdfs, temp_tf_tbls)
        new_sdf = linker._db_api.register(
            con.table(new_view), table_name=f"__splink__inc_new_{tok}", dataset_display_name="delta"
        )
        score_thr: float | None = None if keep_subthreshold else float(threshold_weight)
        within_sdf, between_sdf = _run_splink_predict_calls(linker, ex_views, new_sdf, len(unscored), score_thr)
        if evaluated_raw_out is not None:
            evaluated_raw_out.update(q_to_raw.values())
        def_src = next(iter(ex_views), "default")
        _record_scored_sdf_edges(
            con,
            between_sdf,
            uid_col=uid_col,
            is_ms=is_ms,
            is_link_only=s_link_only,
            src_canon_map=src_canon_map,
            q_to_raw=q_to_raw,
            edges_by_uid=edges_by_uid,
            within=False,
            persisted_rows=persisted_rows,
            default_src=def_src,
            edge_idx=eff_idx,
        )
        _record_scored_sdf_edges(
            con,
            within_sdf,
            uid_col=uid_col,
            is_ms=is_ms,
            is_link_only=s_link_only,
            src_canon_map=src_canon_map,
            q_to_raw=q_to_raw,
            edges_by_uid=edges_by_uid,
            within=True,
            persisted_rows=persisted_rows,
            default_src="delta",
            edge_idx=eff_idx,
        )
    finally:
        _c.drop_sdfs(within_sdf, between_sdf, new_sdf, *tf_sdfs, force=True, evict_linker=linker)
        if linker is not None:
            _c.drop_sdfs(*(getattr(linker, "_input_tables_dict", None) or {}).values(), force=True, evict_linker=linker)
            _c.drop_created_tables(con, linker)
        drop_temp_views(con, temp_views)
        drop_tbls = (
            (*created_new_tbls, *created_ex_tbls)
            if keep_tf_tables
            else (*temp_tf_tbls, *created_new_tbls, *created_ex_tbls)
        )
        for t in drop_tbls:
            su.drop_rel(con, t)
        if raw_new_name is not None:
            with contextlib.suppress(Exception):
                con.unregister(raw_new_name)
    return persisted_rows


def _lookup_staged_overlay_edges(
    con: duckdb.DuckDBPyConnection,
    query_cmp: list[str],
    cmp_to_raw: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    edges_by_uid: dict[str, list[dict[str, Any]]],
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    if not query_cmp or not _table_exists(con, "_fused_inc_edges_overlay"):
        return
    eff_idx = edge_idx if edge_idx is not None else {}
    use_cmp = is_ms or bool(src_canon_map)
    ul_sql = "qual_uid_l" if is_ms else "unique_id_l"
    ur_sql = "qual_uid_r" if is_ms else "unique_id_r"
    ul_cmp = _normalize_uid_col_sql(ul_sql, src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else ul_sql
    ur_cmp = _normalize_uid_col_sql(ur_sql, src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else ur_sql
    cmp_set = set(query_cmp)
    q = f"SELECT {ul_sql}, {ur_sql}, {ul_cmp}, {ur_cmp}, COALESCE(match_weight, 0.0) FROM _fused_inc_edges_overlay WHERE {ul_cmp} IN (SELECT UNNEST(?::VARCHAR[])) OR {ur_cmp} IN (SELECT UNNEST(?::VARCHAR[]))"  # noqa: S608
    for ul, ur, ul_c, ur_c, mw in con.execute(q, [query_cmp, query_cmp]).fetchall():
        ul_s, ur_s, ul_cs, ur_cs, mw_f = str(ul), str(ur), str(ul_c), str(ur_c), float(mw or 0.0)
        if ul_cs in cmp_set:
            _upsert_edge_link(
                edges_by_uid, cmp_to_raw.get(ul_cs, ul_s), ur_s, mw_f, src_canon_map, is_ms=is_ms, edge_idx=eff_idx
            )
        if ur_cs in cmp_set:
            _upsert_edge_link(
                edges_by_uid, cmp_to_raw.get(ur_cs, ur_s), ul_s, mw_f, src_canon_map, is_ms=is_ms, edge_idx=eff_idx
            )


def _load_staged_rescored_cmp(
    con: duckdb.DuckDBPyConnection, src_canon_map: Mapping[str, str], *, is_ms: bool
) -> set[str]:
    if not _table_exists(con, "_fused_inc_rescored_uids"):
        return set()
    col = "qual_uid" if (is_ms or src_canon_map) else "bare_uid"
    return {
        _uid_cmp_key(str(r[0]), is_ms=is_ms, src_canon_map=src_canon_map)
        for r in con.execute(f"SELECT {col} FROM _fused_inc_rescored_uids").fetchall()  # noqa: S608
        if r[0] is not None
    }


def _scored_edge_uid_exprs(
    edge_cols: AbstractSet[str], q_el: str, q_er: str, src_canon_map: Mapping[str, str], *, is_ms: bool
) -> tuple[str, str, str, str]:
    if is_ms and {"source_dataset_l", "source_dataset_r"} <= edge_cols:
        return (
            _qualify_uid_sql(q_el, "source_dataset_l", src_canon_map),
            _qualify_uid_sql(q_er, "source_dataset_r", src_canon_map),
            _qualify_uid_sql(q_el, "source_dataset_l", src_canon_map, lower_pfx=True),
            _qualify_uid_sql(q_er, "source_dataset_r", src_canon_map, lower_pfx=True),
        )
    if is_ms or src_canon_map:
        return (
            _normalize_uid_col_sql(q_el, src_canon_map, is_ms=is_ms),
            _normalize_uid_col_sql(q_er, src_canon_map, is_ms=is_ms),
            _normalize_uid_col_sql(q_el, src_canon_map, lower_pfx=True, is_ms=is_ms),
            _normalize_uid_col_sql(q_er, src_canon_map, lower_pfx=True, is_ms=is_ms),
        )
    return (
        f"CAST({q_el} AS VARCHAR)",
        f"CAST({q_er} AS VARCHAR)",
        f"CAST({q_el} AS VARCHAR)",
        f"CAST({q_er} AS VARCHAR)",
    )


def _lookup_existing_scored_edges(
    con: duckdb.DuckDBPyConnection,
    existing_edges_table: str,
    query_cmp: list[str],
    cmp_to_raw: Mapping[str, str],
    eff_uid_cols: Sequence[str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    edges_by_uid: dict[str, list[dict[str, Any]]],
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> None:
    eff_idx = edge_idx if edge_idx is not None else {}
    if _table_exists(con, existing_edges_table):
        edge_cols_raw = su.describe_cols(con, existing_edges_table)
        edge_cols = {c.lower() for c in edge_cols_raw}
        pref_uid = next(
            (u for u in eff_uid_cols if f"{u.lower()}_l" in edge_cols and f"{u.lower()}_r" in edge_cols), None
        )
        el_col, er_col = (
            su.resolve_pair_id_col(edge_cols_raw, "l", preferred_uid=pref_uid),
            su.resolve_pair_id_col(edge_cols_raw, "r", preferred_uid=pref_uid),
        )
        if el_col and er_col:
            cmp_set = set(query_cmp)
            rescored_cmp = _load_staged_rescored_cmp(con, src_canon_map, is_ms=is_ms)
            ul_sql, ur_sql, ul_cmp, ur_cmp = _scored_edge_uid_exprs(
                edge_cols, su.escape_identifier(el_col), su.escape_identifier(er_col), src_canon_map, is_ms=is_ms
            )
            mw_sql = "COALESCE(match_weight, 0.0)" if "match_weight" in edge_cols else "0.0::DOUBLE"
            q = f"SELECT {ul_sql}, {ur_sql}, {ul_cmp}, {ur_cmp}, {mw_sql} FROM {su.escape_identifier(existing_edges_table)} WHERE {ul_cmp} IN (SELECT UNNEST(?::VARCHAR[])) OR {ur_cmp} IN (SELECT UNNEST(?::VARCHAR[]))"  # noqa: S608
            for ul, ur, ul_c, ur_c, mw in con.execute(q, [query_cmp, query_cmp]).fetchall():
                ul_s, ur_s, ul_cs, ur_cs, mw_f = (
                    str(ul),
                    str(ur),
                    str(ul_c),
                    str(ur_c),
                    float(mw if mw is not None else 0.0),
                )
                if rescored_cmp and (ul_cs in rescored_cmp or ur_cs in rescored_cmp):
                    continue
                if ul_cs in cmp_set:
                    _upsert_edge_link(
                        edges_by_uid,
                        cmp_to_raw.get(ul_cs, ul_s),
                        ur_s,
                        mw_f,
                        src_canon_map,
                        is_ms=is_ms,
                        keep_max=True,
                        edge_idx=eff_idx,
                    )
                if ur_cs in cmp_set:
                    _upsert_edge_link(
                        edges_by_uid,
                        cmp_to_raw.get(ur_cs, ur_s),
                        ul_s,
                        mw_f,
                        src_canon_map,
                        is_ms=is_ms,
                        keep_max=True,
                        edge_idx=eff_idx,
                    )
    _lookup_staged_overlay_edges(
        con, query_cmp, cmp_to_raw, src_canon_map, is_ms=is_ms, edges_by_uid=edges_by_uid, edge_idx=eff_idx
    )


def _collect_explicit_rescored_links(
    new_records: Sequence[dict[str, Any]],
    eff_uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    scored_rows_out: list[tuple[str, str, str, str, str, str, float, float]] | None,
    rescored_uids_out: list[tuple[str, str]] | None,
) -> None:
    for r in new_records:
        if (
            not isinstance(r.get("candidate_links"), list)
            or (u := _extract_uid(r, eff_uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is None
        ):
            continue
        r_u = str(u)
        src_u, bare_u = _bridge_src_and_bare_uid(r_u, r, src_canon_map, is_ms=is_ms)
        q_u = _qualify_uid(r_u, _ci_get(r, "source_dataset"), is_ms, src_canon_map)
        if rescored_uids_out is not None:
            rescored_uids_out.append((q_u, bare_u))
        if scored_rows_out is None:
            continue
        for lnk in r.get("candidate_links") or ():
            if (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None or _uid_cmp_key(
                t_norm, is_ms=is_ms, src_canon_map=src_canon_map
            ) == _uid_cmp_key(q_u, is_ms=is_ms, src_canon_map=src_canon_map):
                continue
            mw_f = float(lnk.get("match_weight") or 0.0)
            mp_f = 1.0 / (1.0 + math.pow(2.0, -mw_f))
            t_src = _strip_src_pfx(
                str(
                    _ci_get(lnk, "target_source_dataset", "source_dataset")
                    or (t_norm.split(":", 1)[0] if is_ms and ":" in t_norm else src_u)
                )
            )
            t_can = src_canon_map.get(t_src.lower(), t_src)
            t_bare = _bare_from_qualified(t_norm, t_can, t_norm, is_ms=is_ms)
            scored_rows_out.append((src_u, bare_u, q_u, t_can, t_bare, t_norm, mw_f, mp_f))


def _record_needs_splink_scoring(
    rec: dict[str, Any],
    eff_uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    edges_by_uid: Mapping[str, Any],
    skip_cols: AbstractSet[str],
    *,
    force_rescore: bool,
) -> bool:
    if isinstance(rec.get("candidate_links"), list):
        return False
    if (u := _extract_uid(rec, eff_uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is None:
        return False
    if not force_rescore and str(u) in edges_by_uid:
        return False
    return any(k.lower() not in skip_cols and v is not None and str(v).strip() != "" for k, v in rec.items())


def _find_missing_link_edges(
    con: duckdb.DuckDBPyConnection,
    existing_edges_table: str,
    new_records: Sequence[dict[str, Any]],
    *,
    store: ProjectStore | None = None,
    clusters_table: str = "clusters",
    threshold_weight: float = 0.0,
    model_version: str = "v0001",
    is_ms: bool = False,
    cfg: Mapping[str, Any] | None = None,
    uid_cols: Sequence[str] = (),
    force_rescore: bool = False,
    scored_rows_out: list[tuple[str, str, str, str, str, str, float, float]] | None = None,
    rescored_uids_out: list[tuple[str, str]] | None = None,
    keep_tf_tables: bool = False,
    keep_subthreshold: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    del clusters_table
    edges_by_uid: dict[str, list[dict[str, Any]]] = {}
    edge_idx: dict[str, dict[str, dict[str, Any]]] = {}
    eff_cfg = (
        cfg
        if cfg is not None
        else (store.read_config() if (store is not None and hasattr(store, "read_config")) else None)
    )
    eff_uid_cols = tuple(uid_cols) if uid_cols else _configured_uid_cols(eff_cfg)
    src_uid_map, src_canon_map = _configured_source_uid_map(eff_cfg), _effective_source_canon_map(con, store, eff_cfg)
    if force_rescore:
        _collect_explicit_rescored_links(
            new_records,
            eff_uid_cols,
            src_uid_map,
            src_canon_map,
            is_ms=is_ms,
            scored_rows_out=scored_rows_out,
            rescored_uids_out=rescored_uids_out,
        )
    key_pairs = [
        (u_s, _qualify_uid(u_s, _ci_get(r, "source_dataset"), is_ms, src_canon_map))
        for r in new_records
        if not isinstance(r.get("candidate_links"), list)
        and (u := _extract_uid(r, eff_uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is not None
        for u_s in (str(u),)
    ]
    if not key_pairs:
        return edges_by_uid
    use_cmp = is_ms or bool(src_canon_map)
    query_cmp = list(
        dict.fromkeys(
            (_lower_pfx(q_u, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else q_u) for _, q_u in key_pairs
        )
    )
    cmp_to_raw = {
        (_lower_pfx(q_u, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else q_u): r_u
        for r_u, q_u in key_pairs
    }
    if not force_rescore:
        _lookup_existing_scored_edges(
            con,
            existing_edges_table,
            query_cmp,
            cmp_to_raw,
            eff_uid_cols,
            src_canon_map,
            is_ms=is_ms,
            edges_by_uid=edges_by_uid,
            edge_idx=edge_idx,
        )
    skip_cols = _META_RECORD_COLS | {u.lower() for u in eff_uid_cols}
    unscored = [
        r
        for r in new_records
        if _record_needs_splink_scoring(
            r, eff_uid_cols, src_uid_map, src_canon_map, edges_by_uid, skip_cols, force_rescore=force_rescore
        )
    ]
    evaluated_raw: set[str] = set()
    if unscored:
        ent_tbls = _discover_existing_entity_tables(con, store, eff_cfg)
        scored_rows = _score_unscored_with_splink(
            con,
            unscored,
            ent_tbls,
            edges_by_uid,
            store=store,
            cfg=eff_cfg,
            threshold_weight=float(threshold_weight),
            model_version=model_version,
            is_ms=is_ms,
            uid_cols=eff_uid_cols,
            src_uid_map=src_uid_map,
            src_canon_map=src_canon_map,
            evaluated_raw_out=evaluated_raw,
            keep_tf_tables=keep_tf_tables,
            keep_subthreshold=keep_subthreshold,
            edge_idx=edge_idx,
        )
        if scored_rows_out is not None:
            scored_rows_out.extend(scored_rows)
        if force_rescore and rescored_uids_out is not None and evaluated_raw:
            rescored_uids_out.extend(
                (
                    q_u,
                    _bare_from_qualified(q_u, "", r_u, is_ms=False)
                    if not is_ms
                    else (q_u.split(":", 1)[1] if ":" in q_u else r_u),
                )
                for r_u, q_u in key_pairs
                if r_u in evaluated_raw
            )
    if force_rescore and (
        missing_cmp := [
            c for c, raw_u in cmp_to_raw.items() if raw_u not in edges_by_uid and raw_u not in evaluated_raw
        ]
    ):
        _lookup_existing_scored_edges(
            con,
            existing_edges_table,
            missing_cmp,
            cmp_to_raw,
            eff_uid_cols,
            src_canon_map,
            is_ms=is_ms,
            edges_by_uid=edges_by_uid,
            edge_idx=edge_idx,
        )
    return edges_by_uid
