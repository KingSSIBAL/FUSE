"""Splink Layer Linker Factory, Prediction & Pool Scoring Adapters (V4, P-03, P-04, P-16, A-07)."""

from __future__ import annotations

import contextlib
import logging
import math
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import duckdb
import pyarrow.parquet as pq
from splink import DuckDBAPI, SettingsCreator
from splink import Linker as Linker

from fused_engine.sqlutil import canon_src_sql as canon_src_sql
from fused_engine.sqlutil import (
    copy_parquet_atomic,
    drop_rel,
    escape_identifier,
    format_join_key_expr,
    project_select_sql,
    sql_str,
)

from . import _compat as _c
from .settings import compile_settings

type _Con = duckdb.DuckDBPyConnection
type _P = Path | str
type _Chk = tuple[int, int] | None


def _normalize_linker_inputs(
    input_tables: Mapping[str, str | duckdb.DuckDBPyRelation] | Sequence[str] | str,
) -> dict[str, Any]:
    if isinstance(input_tables, str):
        tmap: dict[str, Any] = {input_tables: input_tables}
    elif isinstance(input_tables, Mapping):
        tmap = dict(input_tables)
    elif isinstance(input_tables, Sequence):
        seq: Sequence[Any] = input_tables
        tmap = {str(t if isinstance(t, str) else getattr(t, "alias", f"__input_{i}")): t for i, t in enumerate(seq)}
    else:
        raise TypeError(f"Unsupported input_tables type: {type(input_tables)}")
    if not tmap:
        raise ValueError("input_tables must not be empty")
    return tmap


def _resolve_input_relation(con: _Con, alias: str, ref: Any) -> duckdb.DuckDBPyRelation:
    if isinstance(ref, duckdb.DuckDBPyRelation):
        return ref
    if not isinstance(ref, str):
        raise TypeError(f"Unsupported table reference type for alias '{alias}': {type(ref)}")
    for cand in (ref, f"src_{ref[5:]}") if ref.startswith("norm_") else (ref,):
        with contextlib.suppress(Exception):
            return con.table(cand)
    raise ValueError(f"Input table '{ref}' (alias '{alias}') missing")


def _prepare_linker_settings(settings: SettingsCreator | dict[str, Any]) -> SettingsCreator | dict[str, Any]:
    if not isinstance(settings, dict):
        return settings
    clean_settings = {k: v for k, v in settings.items() if not str(k).startswith("__fuse_")}
    return compile_settings(clean_settings, allow_empty_comparisons=not clean_settings.get("comparisons"))


def create_splink_linker(
    con: _Con,
    input_tables: Mapping[str, str | duckdb.DuckDBPyRelation] | Sequence[str] | str,
    settings: SettingsCreator | dict[str, Any],
    temp_dir: _P | None = None,
    **kw: Any,
) -> Linker:
    if temp_dir is not None:
        Path(temp_dir).resolve().mkdir(parents=True, exist_ok=True)
    db_api = DuckDBAPI(connection=getattr(con, "_raw", con))
    tmap = _normalize_linker_inputs(input_tables)
    tok = uuid.uuid4().hex[:8]
    sdfs: list[_c.SplinkDataFrame] = []
    try:
        for i, (alias, ref) in enumerate(tmap.items()):
            rel = _resolve_input_relation(con, alias, ref)
            sdf = db_api.register(rel, table_name=f"__splink__input_table_{i}_{tok}")
            sdf.templated_name = sdf.dataset_display_name = alias
            sdfs.append(sdf)
        cfg = _prepare_linker_settings(settings)
        ll, vs = kw.get("log_level", logging.WARNING), bool(kw.get("validate_settings", True))
        return Linker(sdfs[0] if len(sdfs) == 1 else sdfs, settings=cfg, log_level=ll, validate_settings=vs)
    except Exception:
        _c.drop_sdfs(*sdfs, force=True)
        _c.drop_created_tables(con, db_api)
        raise


def _check_pq_path(output_path: _P) -> Path:
    if not str(output_path).endswith(".parquet"):
        raise ValueError(f"output_path must end with '.parquet', got '{output_path}'")
    return Path(output_path).resolve()


def compute_blocked_pairs_for_chunk(
    linker: Linker, left_chunk: _Chk, right_chunk: _Chk, output_path: _P, **kw: Any
) -> Path:
    del kw
    tgt = _check_pq_path(output_path)
    for nm, chk in (("left_chunk", left_chunk), ("right_chunk", right_chunk)):
        if chk is not None and (chk[1] < 1 or chk[0] < 1 or chk[0] > chk[1]):
            raise ValueError(f"Invalid {nm} bounds: {chk}")
    if (con := _c.get_linker_duckdb_con(linker)) is None:
        raise ValueError("Linker db_api does not have an active DuckDB connection")
    bdf: _c.SplinkDataFrame | None = None
    try:
        bdf = linker.inference.compute_blocked_pairs_for_predict_chunk(left_chunk=left_chunk, right_chunk=right_chunk)
        copy_parquet_atomic(con, project_select_sql(con, bdf.physical_name), tgt)
    finally:
        _c.drop_sdfs(bdf)
    return tgt


def _prior_side_id_exprs(cols: set[str], uc: str, sc: str, multi: bool) -> str:
    q_ul, q_ur = escape_identifier(f"{uc}_l"), escape_identifier(f"{uc}_r")
    if multi:
        q_sl, q_sr = escape_identifier(f"{sc}_l"), escape_identifier(f"{sc}_r")
        sl = q_sl if f"{sc}_l" in cols else f"split_part(CAST(join_key_l AS VARCHAR), '-__-', 1) AS {q_sl}"
        ul = q_ul if f"{uc}_l" in cols else f"regexp_replace(CAST(join_key_l AS VARCHAR), '^.*?-__-', '') AS {q_ul}"
        sr = q_sr if f"{sc}_r" in cols else f"split_part(CAST(join_key_r AS VARCHAR), '-__-', 1) AS {q_sr}"
        ur = q_ur if f"{uc}_r" in cols else f"regexp_replace(CAST(join_key_r AS VARCHAR), '^.*?-__-', '') AS {q_ur}"
        return f"{sl}, {ul}, {sr}, {ur}"
    ul = q_ul if f"{uc}_l" in cols else f"join_key_l AS {q_ul}"
    ur = q_ur if f"{uc}_r" in cols else f"join_key_r AS {q_ur}"
    return f"{ul}, {ur}"


def _prior_threshold_where_sql(mw: float, tmw: Any) -> str:
    if tmw is None:
        return ""
    if isinstance(tmw, bool):
        raise ValueError(f"threshold_match_weight must be a real number, got {tmw!r}")
    ft = float(tmw)
    if math.isnan(ft):
        raise ValueError(f"threshold_match_weight must not be NaN, got {tmw!r}")
    if math.isinf(ft):
        return " WHERE 1=0" if ft > 0.0 else ""
    return f" WHERE ({mw}::DOUBLE) >= ({ft}::DOUBLE)"


def _score_blocked_chunk_prior_only(con: _Con, linker: Linker, inp: Path, tgt: Path, tmw: float | None) -> Path:
    mw, mp = _c.linker_prior_mw_mp(linker)
    uc, sc = _pool_settings_cols(linker)
    multi = len(getattr(linker, "_input_tables_dict", None) or {}) > 1
    cols = set(con.read_parquet(str(inp)).columns)
    id_sql = _prior_side_id_exprs(cols, uc, sc, multi)
    mk = 'CAST("match_key" AS VARCHAR) AS "match_key"' if "match_key" in cols else "'0' AS \"match_key\""
    where_sql = _prior_threshold_where_sql(mw, tmw)
    sql = f"SELECT CAST({mw} AS DOUBLE) AS match_weight, CAST({mp} AS DOUBLE) AS match_probability, {id_sql}, {mk} FROM read_parquet({sql_str(inp)}){where_sql}"  # noqa: S608
    copy_parquet_atomic(con, sql, tgt)
    return tgt


def score_blocked_pairs_chunk(linker: Linker, blocked_pairs_path: _P, output_path: _P, **kw: Any) -> Path:
    tgt = _check_pq_path(output_path)
    if not (inp := Path(blocked_pairs_path).resolve()).is_file():
        raise FileNotFoundError(f"Blocked pairs file does not exist: '{inp}'")
    if (con := _c.get_linker_duckdb_con(linker)) is None:
        raise ValueError("Linker db_api does not have an active DuckDB connection")
    raw_tmw = kw.get("threshold_match_weight", -8.0)
    tmw = None if raw_tmw is None else float(raw_tmw)
    if not _c.linker_has_comparisons(linker):
        return _score_blocked_chunk_prior_only(con, linker, inp, tgt, tmw)
    rm = bool(kw.get("retain_matching_columns", False))
    ri = bool(kw.get("retain_intermediate_calculation_columns", False))
    eff_lnk = _c.clone_linker_with_settings(
        linker, retain_matching_columns=rm, retain_intermediate_calculation_columns=ri
    )
    sdf: _c.SplinkDataFrame | None = None
    scored: _c.SplinkDataFrame | None = None
    try:
        api = cast("Any", eff_lnk)._db_api
        sdf = cast(
            "_c.SplinkDataFrame",
            api.register(con.read_parquet(str(inp)), table_name=f"__splink__in_{uuid.uuid4().hex[:8]}"),
        )
        eff_lnk.table_management.register_blocked_pairs_for_predict(sdf)
        scored = eff_lnk.inference.predict(threshold_match_weight=tmw, warning_mode="never")
        copy_parquet_atomic(con, project_select_sql(con, scored.physical_name), tgt)
    finally:
        _c.drop_sdfs(scored)
        _c.drop_sdfs(sdf, force=True, evict_linker=eff_lnk)
    return tgt


def _pool_rel(con: _Con, src: Any) -> duckdb.DuckDBPyRelation:
    if isinstance(src, _c.SplinkDataFrame):
        return src.as_duckdbpyrelation()
    if isinstance(src, duckdb.DuckDBPyRelation):
        return src
    is_pq = isinstance(src, Path) or (isinstance(src, str) and (src.endswith(".parquet") or Path(src).is_file()))
    if is_pq:
        if not (p := Path(src)).is_file():
            raise FileNotFoundError(f"Pool pairs file does not exist: '{p}'")
        return con.read_parquet(str(p.resolve()))
    if isinstance(src, str):
        try:
            return con.table(src)
        except Exception as exc:
            raise ValueError(f"Table '{src}' not found in DuckDB catalog: {exc}") from exc
    raise TypeError(f"Unsupported pool_pairs_table type: {type(src)}")


def _pool_settings_cols(linker: Linker) -> tuple[str, str]:
    uc, sc = _c.linker_uid_and_src_cols(linker, default_src="source_dataset")
    return uc, sc or "source_dataset"


def canonical_pair_id_sql(sl_expr: str, ul_expr: str, sr_expr: str, ur_expr: str) -> str:
    c_sl = canon_src_sql(sl_expr)
    c_sr = canon_src_sql(sr_expr)
    u_l = f"CAST({ul_expr} AS VARCHAR)"
    u_r = f"CAST({ur_expr} AS VARCHAR)"
    cond = f"({c_sl} < {c_sr} OR ({c_sl} = {c_sr} AND {u_l} <= {u_r}))"
    o_sl = f"CASE WHEN {cond} THEN {c_sl} ELSE {c_sr} END"
    o_ul = f"CASE WHEN {cond} THEN {u_l} ELSE {u_r} END"
    o_sr = f"CASE WHEN {cond} THEN {c_sr} ELSE {c_sl} END"
    o_ur = f"CASE WHEN {cond} THEN {u_r} ELSE {u_l} END"
    return f"hash({o_sl}, {o_ul}, {o_sr}, {o_ur})::UBIGINT"


def _first_col(cands: Sequence[str], avail: set[str], default: str | None = None) -> str | None:
    for c in cands:
        if c in avail:
            return c
    return default


def _jk_expr(cols: Sequence[str], side: str, multi: bool, uc: str = "unique_id", sc: str = "source_dataset") -> str:
    cset = set(cols)
    sd = _first_col((f"{sc}_{side}", f"source_dataset_{side}"), cset)
    uid = _first_col((f"{uc}_{side}", f"unique_id_{side}"), cset)
    jk = f"join_key_{side}"
    if expr := format_join_key_expr(uid, sd, jk if jk in cset else None, side, multi_source=multi, quoted_alias=False):
        return expr
    raise ValueError(f"pool_pairs_table schema must contain '{jk}' or '{uc}_{side}' column")


def _default_single_src_sql(rel: duckdb.DuckDBPyRelation, cols: Sequence[str], sc_cfg: str) -> str:
    in_sl = _first_col((f"{sc_cfg}_l", "source_dataset_l"), set(cols))
    if in_sl is None:
        return "'default'"
    with contextlib.suppress(Exception):
        row = rel.project(escape_identifier(in_sl)).limit(1).fetchone()
        if row and row[0] is not None and str(row[0]).strip():
            return sql_str(str(row[0]))
    return "'default'"


def _src_col_expr(src_col: str | None, fallback_src_sql: str) -> str:
    if src_col is None:
        return fallback_src_sql
    return f"COALESCE(CAST({escape_identifier(src_col)} AS VARCHAR), {fallback_src_sql})"


def _build_scored_pool_select(sc: list[str], uc: str, sc_cfg: str, fallback_src_sql: str) -> tuple[str, str, str]:
    sc_set = set(sc)
    ul = escape_identifier(_first_col((f"{uc}_l", "unique_id_l", "join_key_l"), sc_set, "join_key_l") or "join_key_l")
    ur = escape_identifier(_first_col((f"{uc}_r", "unique_id_r", "join_key_r"), sc_set, "join_key_r") or "join_key_r")
    sl_e = _src_col_expr(_first_col((f"{sc_cfg}_l", "source_dataset_l"), sc_set), fallback_src_sql)
    sr_e = _src_col_expr(_first_col((f"{sc_cfg}_r", "source_dataset_r"), sc_set), fallback_src_sql)
    items = [escape_identifier(c) for c in sc if c != "pair_id"]
    for name, expr in (
        ("unique_id_l", ul),
        ("unique_id_r", ur),
        ("source_dataset_l", sl_e),
        ("source_dataset_r", sr_e),
    ):
        if name not in sc_set:
            items.append(f"{expr} AS {escape_identifier(name)}")
    pid = f"{canonical_pair_id_sql(sl_e, ul, sr_e, ur)} AS pair_id"
    return ", ".join([*items, pid]), ul, ur


def _score_pool_prior_only(
    con: _Con,
    linker: Linker,
    adapted: duckdb.DuckDBPyRelation,
    uc: str,
    sc_cfg: str,
    fb_src: str,
    multi: bool,
    tmw: Any,
    tgt: Path,
) -> Path:
    mw, mp = _c.linker_prior_mw_mp(linker)
    id_sql = _prior_side_id_exprs(set(), uc, sc_cfg, multi)
    tmp_in = f"_fuse_pool_in_{uuid.uuid4().hex[:8]}"
    tmp_sc = f"_fuse_pool_sc_{uuid.uuid4().hex[:8]}"
    con.register(tmp_in, adapted)
    try:
        where_sql = _prior_threshold_where_sql(mw, tmw)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {escape_identifier(tmp_sc)} AS SELECT CAST({mw} AS DOUBLE) AS match_weight, CAST({mp} AS DOUBLE) AS match_probability, {id_sql}, match_key FROM {escape_identifier(tmp_in)}{where_sql}"  # noqa: S608
        )
        sc = list(con.table(tmp_sc).columns)
        sel, ul, ur = _build_scored_pool_select(sc, uc, sc_cfg, fb_src)
        copy_parquet_atomic(con, f"SELECT {sel} FROM {escape_identifier(tmp_sc)} ORDER BY {ul}, {ur}", tgt)  # noqa: S608
    finally:
        drop_rel(con, tmp_sc)
        with contextlib.suppress(Exception):
            con.unregister(tmp_in)
    return tgt


def score_pool_pairs(linker: Linker, pool_pairs_table: Any, output_path: _P, **kw: Any) -> Path:
    tgt = _check_pq_path(output_path)
    if (con := _c.get_linker_duckdb_con(linker)) is None:
        raise ValueError("Linker db_api does not have an active DuckDB connection")
    uc, sc_cfg = _pool_settings_cols(linker)
    rel = _pool_rel(con, pool_pairs_table)
    cols = rel.columns
    multi = len(getattr(linker, "_input_tables_dict", None) or {}) > 1
    fb_src = "'default'" if multi else _default_single_src_sql(rel, cols, sc_cfg)
    mk = "COALESCE(CAST(match_key AS VARCHAR), '0')" if "match_key" in cols else "'0'"
    proj = f"{mk} AS match_key, {_jk_expr(cols, 'l', multi, uc, sc_cfg)}, {_jk_expr(cols, 'r', multi, uc, sc_cfg)}"
    adapted = rel.project(proj)
    tmw = kw.get("threshold_match_weight")
    if not _c.linker_has_comparisons(linker):
        return _score_pool_prior_only(con, linker, adapted, uc, sc_cfg, fb_src, multi, tmw, tgt)
    eff_lnk = _c.clone_linker_with_settings(
        linker, retain_matching_columns=False, retain_intermediate_calculation_columns=False
    )
    sdf: _c.SplinkDataFrame | None = None
    scored: _c.SplinkDataFrame | None = None
    try:
        sdf = cast(
            "_c.SplinkDataFrame",
            cast("Any", eff_lnk)._db_api.register(adapted, table_name=f"__splink__in_{uuid.uuid4().hex[:8]}"),
        )
        eff_lnk.table_management.register_blocked_pairs_for_predict(sdf)
        scored = eff_lnk.inference.predict(threshold_match_weight=tmw, warning_mode="never")
        sc = list(con.table(scored.physical_name).columns)
        sel, ul, ur = _build_scored_pool_select(sc, uc, sc_cfg, fb_src)
        pt = escape_identifier(scored.physical_name)
        copy_parquet_atomic(con, f"SELECT {sel} FROM {pt} ORDER BY {ul}, {ur}", tgt)  # noqa: S608
    finally:
        _c.drop_sdfs(scored)
        _c.drop_sdfs(sdf, force=True, evict_linker=eff_lnk)
    return tgt


def _resolve_flip_id_col(cols: Sequence[str], side: str) -> str:
    cset, other = set(cols), ("r" if side == "l" else "l")
    for cand in (f"unique_id_{side}", f"join_key_{side}", f"id_{side}", f"uid_{side}"):
        if cand in cset:
            return cand
    sfx = f"_{side}"
    for c in cols:
        if (
            c.endswith(sfx)
            and (base := c[:-2]) != "source_dataset"
            and f"{base}_{other}" in cset
            and base.lower().endswith(("_id", "id"))
        ):
            return c
    for c in cols:
        if (
            c.endswith(sfx)
            and (base := c[:-2]) != "source_dataset"
            and f"{base}_{other}" in cset
            and not c.startswith(("tf_", "gamma_", "bf_", "mw_"))
        ):
            return c
    return f"join_key_{side}"


def _canon_pair_side_exprs(alias: str, ul_col: str, ur_col: str) -> tuple[str, str, str, str]:
    sl = f"COALESCE(CAST({alias}.\"source_dataset_l\" AS VARCHAR), '')"
    sr = f"COALESCE(CAST({alias}.\"source_dataset_r\" AS VARCHAR), '')"
    ul = f"CAST({alias}.{ul_col} AS VARCHAR)"
    ur = f"CAST({alias}.{ur_col} AS VARCHAR)"
    cond = f"({sl} < {sr} OR ({sl} = {sr} AND {ul} <= {ur}))"
    return (
        f"CASE WHEN {cond} THEN {sl} ELSE {sr} END",
        f"CASE WHEN {cond} THEN {ul} ELSE {ur} END",
        f"CASE WHEN {cond} THEN {sr} ELSE {sl} END",
        f"CASE WHEN {cond} THEN {ur} ELSE {ul} END",
    )


def _fallback_flip_join_clause(pc_list: list[str], cc_list: list[str], pc: set[str], cc: set[str]) -> str:
    ulp, urp = (
        escape_identifier(_resolve_flip_id_col(pc_list, "l")),
        escape_identifier(_resolve_flip_id_col(pc_list, "r")),
    )
    ulc, urc = (
        escape_identifier(_resolve_flip_id_col(cc_list, "l")),
        escape_identifier(_resolve_flip_id_col(cc_list, "r")),
    )
    if {"source_dataset_l", "source_dataset_r"} <= pc and {"source_dataset_l", "source_dataset_r"} <= cc:
        p0, p1, p2, p3 = _canon_pair_side_exprs("p", ulp, urp)
        c0, c1, c2, c3 = _canon_pair_side_exprs("c", ulc, urc)
        return f"({p0}) = ({c0}) AND ({p1}) = ({c1}) AND ({p2}) = ({c2}) AND ({p3}) = ({c3})"
    pul, pur = f"CAST(p.{ulp} AS VARCHAR)", f"CAST(p.{urp} AS VARCHAR)"
    cul, cur = f"CAST(c.{ulc} AS VARCHAR)", f"CAST(c.{urc} AS VARCHAR)"
    return f"LEAST({pul}, {pur}) = LEAST({cul}, {cur}) AND GREATEST({pul}, {pur}) = GREATEST({cul}, {cur})"


def compute_pool_flip_rate(
    con: _Con,
    pool_prev_path: _P,
    pool_curr_path: _P,
    threshold_weight: float = 0.0,
    prev_threshold_weight: float | None = None,
) -> tuple[int, float]:
    pp = Path(pool_prev_path).resolve()
    cp = Path(pool_curr_path).resolve()
    if not pp.is_file() or not cp.is_file():
        return 0, 0.0
    pc_list = list(pq.read_schema(pp).names)
    cc_list = list(pq.read_schema(cp).names)
    pc = set(pc_list)
    cc = set(cc_list)
    jc = (
        'p."pair_id" = c."pair_id"'
        if ("pair_id" in pc and "pair_id" in cc)
        else _fallback_flip_join_clause(pc_list, cc_list, pc, cc)
    )
    ctw = float(threshold_weight)
    ptw = ctw if prev_threshold_weight is None else float(prev_threshold_weight)
    ps = sql_str(pp.as_posix())
    cs = sql_str(cp.as_posix())
    q = (
        "SELECT COUNT(*), COALESCE(SUM(CASE WHEN "  # noqa: S608
        '(COALESCE(p."match_weight" IS NOT NULL AND NOT isnan(p."match_weight") AND p."match_weight" >= CAST(? AS DOUBLE), FALSE) '
        '<> COALESCE(c."match_weight" IS NOT NULL AND NOT isnan(c."match_weight") AND c."match_weight" >= CAST(? AS DOUBLE), FALSE)) '
        f"THEN 1 ELSE 0 END), 0) FROM read_parquet({ps}) p FULL OUTER JOIN read_parquet({cs}) c ON {jc}"
    )
    if not (row := con.execute(q, [ptw, ctw]).fetchone()) or not row[0]:
        return 0, 0.0
    flips = int(row[1] or 0)
    return flips, float(flips) / float(int(row[0]))
