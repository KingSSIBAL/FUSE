"""Scored-edge Parquet merging, pruning, view mounting, and physical table persistence."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import _normalize_uid_col_sql, _qualify_uid_sql, _table_exists
from fused_engine.splink_layer.predict import canonical_pair_id_sql
from fused_engine.storage.models import canonical_model_version_id, version_variants
from fused_engine.storage.store import _scored_bases, _ver_key

from .staging import _replace_view_atomic

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import duckdb

    from fused_engine.storage.store import ProjectStore

    from .backup import _PersistBackupState

_FIXED_EDGE_COL_SQL: dict[str, str] = {
    "source_dataset_l": "o.source_dataset_l",
    "source_dataset_r": "o.source_dataset_r",
    "match_weight": "o.match_weight",
    "match_probability": "o.match_probability",
    "probability": "o.match_probability",
    "match_key": "'0'::VARCHAR",
    "pair_id": canonical_pair_id_sql("o.source_dataset_l", "o.unique_id_l", "o.source_dataset_r", "o.unique_id_r"),
}


def _is_int_sql_type(ctype: str) -> bool:
    return "INT" in ctype.strip().upper()


def _edge_id_sql_type(ctype: str, *, allow_int_uid: bool) -> str:
    return ctype if (allow_int_uid or not _is_int_sql_type(ctype)) else "VARCHAR"


def _overlay_col_fits_sql_type(con: duckdb.DuckDBPyConnection, col_expr: str, target_type: str) -> bool:
    if not _is_int_sql_type(target_type):
        return True
    row = con.execute(
        f"SELECT 1 FROM _fused_inc_edges_overlay o "  # noqa: S608
        f"WHERE {col_expr} IS NOT NULL AND ("
        f"TRY_CAST({col_expr} AS {target_type}) IS NULL "
        f"OR CAST(TRY_CAST({col_expr} AS {target_type}) AS VARCHAR) != CAST({col_expr} AS VARCHAR)"
        ") LIMIT 1"
    ).fetchone()
    return row is None


def _overlay_allows_bigint_uids(
    con: duckdb.DuckDBPyConnection, *, is_ms: bool = False, has_src: bool = True, target_type: str = "BIGINT"
) -> bool:
    ul_c, ur_c = ("o.qual_uid_l", "o.qual_uid_r") if (is_ms and not has_src) else ("o.unique_id_l", "o.unique_id_r")
    return _overlay_col_fits_sql_type(con, ul_c, target_type) and _overlay_col_fits_sql_type(con, ur_c, target_type)


def _overlay_fits_edge_id_types(
    con: duckdb.DuckDBPyConnection, desc: Sequence[tuple[str, str]], el: str, er: str, *, is_ms: bool, has_src: bool
) -> bool:
    uid_l = "o.unique_id_l" if (not is_ms or has_src) else "o.qual_uid_l"
    uid_r = "o.unique_id_r" if (not is_ms or has_src) else "o.qual_uid_r"
    left_cols = {el.lower(), "unique_id_l", *(("join_key_l",) if not is_ms else ())}
    right_cols = {er.lower(), "unique_id_r", *(("join_key_r",) if not is_ms else ())}
    for cname, ctype in desc:
        if not _is_int_sql_type(ctype):
            continue
        cl = cname.lower()
        if cl in left_cols and not _overlay_col_fits_sql_type(con, uid_l, ctype):
            return False
        if cl in right_cols and not _overlay_col_fits_sql_type(con, uid_r, ctype):
            return False
    return True


def _edge_overlay_col_expr(
    cname: str,
    ctype: str,
    *,
    uid_l_col: str = "unique_id_l",
    uid_r_col: str = "unique_id_r",
    is_ms: bool,
    has_src_cols: bool,
    allow_int_uid: bool,
) -> str:
    col_l, qc = cname.lower(), su.escape_identifier(cname)
    if fixed := _FIXED_EDGE_COL_SQL.get(col_l):
        return f"{fixed} AS {qc}"
    uid_l = "o.unique_id_l" if (not is_ms or has_src_cols) else "o.qual_uid_l"
    uid_r = "o.unique_id_r" if (not is_ms or has_src_cols) else "o.qual_uid_r"
    id_type = _edge_id_sql_type(ctype, allow_int_uid=allow_int_uid)
    jk_type = "VARCHAR" if is_ms else id_type
    if col_l == "join_key_l":
        return f"TRY_CAST({"o.source_dataset_l || '-__-' || o.unique_id_l" if is_ms else uid_l} AS {jk_type}) AS {qc}"
    if col_l == "join_key_r":
        return f"TRY_CAST({"o.source_dataset_r || '-__-' || o.unique_id_r" if is_ms else uid_r} AS {jk_type}) AS {qc}"
    if col_l in (uid_l_col.lower(), "unique_id_l"):
        return f"TRY_CAST({uid_l} AS {id_type}) AS {qc}"
    if col_l in (uid_r_col.lower(), "unique_id_r"):
        return f"TRY_CAST({uid_r} AS {id_type}) AS {qc}"
    return f"NULL::{ctype} AS {qc}"


def _widen_physical_edge_id_cols(
    con: duckdb.DuckDBPyConnection,
    q_tbl: str,
    desc: list[tuple[str, str]],
    el: str,
    er: str,
    *,
    is_ms: bool,
    allow_int: bool,
) -> list[tuple[str, str]]:
    id_cols = {el.lower(), er.lower(), "unique_id_l", "unique_id_r", "join_key_l", "join_key_r"}
    updated: list[tuple[str, str]] = []
    for c, ct in desc:
        cl = c.lower()
        need_widen = (
            cl in id_cols
            and "INT" in ct.strip().upper()
            and (not allow_int or (is_ms and cl in ("join_key_l", "join_key_r")))
        )
        if need_widen:
            con.execute(f"ALTER TABLE {q_tbl} ALTER COLUMN {su.escape_identifier(c)} SET DATA TYPE VARCHAR")
            updated.append((c, "VARCHAR"))
        else:
            updated.append((c, ct))
    return updated


def _edge_table_endpoint_cmp_sql(
    alias: str, q_col: str, side: str, src_canon_map: Mapping[str, str], *, is_ms: bool, has_src: bool
) -> str:
    col_ref = f"{alias}.{q_col}"
    if is_ms and has_src:
        return _qualify_uid_sql(col_ref, f"{alias}.source_dataset_{side}", src_canon_map, lower_pfx=True, is_ms=True)
    if is_ms or src_canon_map:
        return _normalize_uid_col_sql(col_ref, src_canon_map, lower_pfx=True, is_ms=is_ms)
    return f"CAST({col_ref} AS VARCHAR)"


def _edge_pair_match_cond(
    alias: str, q_el: str, q_er: str, src_canon_map: Mapping[str, str], *, is_ms: bool, has_src: bool
) -> str:
    t_ul = _edge_table_endpoint_cmp_sql(alias, q_el, "l", src_canon_map, is_ms=is_ms, has_src=has_src)
    t_ur = _edge_table_endpoint_cmp_sql(alias, q_er, "r", src_canon_map, is_ms=is_ms, has_src=has_src)
    use_cmp = is_ms or bool(src_canon_map)
    o_ul = (
        _normalize_uid_col_sql("o.qual_uid_l", src_canon_map, lower_pfx=True, is_ms=is_ms)
        if use_cmp
        else "o.unique_id_l"
    )
    o_ur = (
        _normalize_uid_col_sql("o.qual_uid_r", src_canon_map, lower_pfx=True, is_ms=is_ms)
        if use_cmp
        else "o.unique_id_r"
    )
    return f"LEAST({t_ul}, {t_ur}) = LEAST({o_ul}, {o_ur}) AND GREATEST({t_ul}, {t_ur}) = GREATEST({o_ul}, {o_ur})"


def _edge_rescored_match_cond(
    alias: str, q_el: str, q_er: str, src_canon_map: Mapping[str, str], *, is_ms: bool, has_src: bool
) -> str:
    t_ul = _edge_table_endpoint_cmp_sql(alias, q_el, "l", src_canon_map, is_ms=is_ms, has_src=has_src)
    t_ur = _edge_table_endpoint_cmp_sql(alias, q_er, "r", src_canon_map, is_ms=is_ms, has_src=has_src)
    r_u = (
        _normalize_uid_col_sql("r.qual_uid", src_canon_map, lower_pfx=True, is_ms=is_ms)
        if (is_ms or src_canon_map)
        else "r.bare_uid"
    )
    return f"{t_ul} = {r_u} OR {t_ur} = {r_u}"


def _append_edges_to_physical_table(
    con: duckdb.DuckDBPyConnection,
    tbl: str,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    has_overlay: bool,
    has_rescored: bool,
) -> None:
    desc = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {su.escape_identifier(tbl)}").fetchall()]
    col_low = {c.lower() for c, _ in desc}
    has_src = {"source_dataset_l", "source_dataset_r"} <= col_low
    el = su.resolve_pair_id_col([c for c, _ in desc], "l")
    er = su.resolve_pair_id_col([c for c, _ in desc], "r")
    if not el or not er:
        return
    q_tbl, q_el, q_er = su.escape_identifier(tbl), su.escape_identifier(el), su.escape_identifier(er)
    if has_rescored:
        r_cond = _edge_rescored_match_cond(q_tbl, q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)
        con.execute(f"DELETE FROM {q_tbl} USING _fused_inc_rescored_uids r WHERE {r_cond}")  # noqa: S608
    if not has_overlay:
        return
    allow_int = _overlay_fits_edge_id_types(con, desc, el, er, is_ms=is_ms, has_src=has_src)
    desc = _widen_physical_edge_id_cols(con, q_tbl, desc, el, er, is_ms=is_ms, allow_int=allow_int)
    projs = ", ".join(
        _edge_overlay_col_expr(
            c, ct, uid_l_col=el, uid_r_col=er, is_ms=is_ms, has_src_cols=has_src, allow_int_uid=allow_int
        )
        for c, ct in desc
    )
    pair_cond = _edge_pair_match_cond(q_tbl, q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)
    con.execute(
        f"DELETE FROM {q_tbl} USING _fused_inc_edges_overlay o WHERE {pair_cond}; INSERT INTO {q_tbl} SELECT {projs} FROM _fused_inc_edges_overlay o;"  # noqa: S608
    )


def _find_version_scored_dir(store: ProjectStore, model_version: str, cfg: Mapping[str, Any] | None) -> Path:
    pdir = store.pairs_dir
    ah = str((cfg or {}).get("active_blocking_hash") or "").strip()
    v_tags = set(version_variants(model_version))
    if pdir.is_dir():
        candidates = [
            vd for b in _scored_bases(pdir, ah or None) for vd in b.iterdir() if vd.is_dir() and vd.name in v_tags
        ]
        if candidates:
            return max(candidates, key=lambda d: (_ver_key(d), str(d)))
    return pdir / (ah or "incremental") / "scored" / canonical_model_version_id(model_version)


def _mount_version_scored_views(
    con: duckdb.DuckDBPyConnection, store: ProjectStore, vd: Path, *, update_active: bool
) -> None:
    raw_con = getattr(con, "_raw", con)
    v_rel = f"scored_{vd.name}"
    all_pqs = [f for f in sorted(vd.glob("*.parquet")) if f.is_file() and su.is_valid_parquet(f)]
    if not all_pqs:
        su.drop_rel(raw_con, v_rel)
        return
    v_sql = f"SELECT * FROM read_parquet([{', '.join(su.sql_str(p.resolve()) for p in all_pqs)}], union_by_name=true)"  # noqa: S608
    _replace_view_atomic(raw_con, v_rel, v_sql)
    if update_active:
        _replace_view_atomic(raw_con, "scored_pairs", v_sql)
        if hasattr(store, "update_table_count"):
            store.update_table_count("scored_pairs", sum(pq.read_metadata(f).num_rows for f in all_pqs))


def _build_prune_existence_checks(
    q_el: str,
    q_er: str,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    has_src: bool,
    has_rescored: bool,
    has_overlay: bool,
) -> list[str]:
    checks: list[str] = []
    if has_rescored:
        r_cond = _edge_rescored_match_cond("p", q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)
        checks.append(f"EXISTS (SELECT 1 FROM _fused_inc_rescored_uids r WHERE {r_cond})")  # noqa: S608
    if has_overlay:
        o_cond = _edge_pair_match_cond("p", q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)
        checks.append(f"EXISTS (SELECT 1 FROM _fused_inc_edges_overlay o WHERE {o_cond})")  # noqa: S608
    return checks


def _prune_touched_scored_parquet(
    con: duckdb.DuckDBPyConnection,
    pq_path: Path,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    has_overlay: bool,
    has_rescored: bool,
    backup: _PersistBackupState | None = None,
) -> bool:
    pq_sql = su.sql_str(pq_path.resolve())
    col_names = [str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({pq_sql})").fetchall()]  # noqa: S608
    q_el = su.escape_identifier(su.resolve_pair_id_col(col_names, "l") or "unique_id_l")
    q_er = su.escape_identifier(su.resolve_pair_id_col(col_names, "r") or "unique_id_r")
    has_src = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c in col_names}
    checks = _build_prune_existence_checks(
        q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src, has_rescored=has_rescored, has_overlay=has_overlay
    )
    if (
        not checks
        or con.execute(f"SELECT 1 FROM read_parquet({pq_sql}) p WHERE {' OR '.join(checks)} LIMIT 1").fetchone() is None  # noqa: S608
    ):
        return False
    p_cols = ", ".join(f"p.{su.escape_identifier(c)}" for c in col_names)
    base_q = f"SELECT {p_cols} FROM read_parquet({pq_sql}) p"  # noqa: S608
    if has_rescored:
        base_q = f"{base_q} ANTI JOIN _fused_inc_rescored_uids r ON {_edge_rescored_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"
    if has_overlay:
        base_q = f"SELECT {p_cols} FROM ({base_q}) p ANTI JOIN _fused_inc_edges_overlay o ON {_edge_pair_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"  # noqa: S608
    tmp = "_fused_inc_sib_prune"
    try:
        con.execute(f"CREATE OR REPLACE TEMP TABLE {tmp} AS {base_q}")
        if backup is not None:
            backup.stage_parquet(pq_path)
        su.copy_parquet_atomic(
            con,
            f"SELECT {', '.join(su.escape_identifier(c) for c in col_names)} FROM {tmp}",  # noqa: S608
            pq_path,
        )
    finally:
        su.drop_rel(con, tmp)
    return True


def _default_inc_edge_desc(
    con: duckdb.DuckDBPyConnection, siblings: Sequence[Path], inc_pq: Path, *, had_inc: bool
) -> list[tuple[str, str]]:
    if siblings:
        return [
            (str(r[0]), str(r[1]))
            for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({su.sql_str(siblings[0].resolve())})").fetchall()  # noqa: S608
        ]
    if had_inc:
        return [
            (str(r[0]), str(r[1]))
            for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({su.sql_str(inc_pq.resolve())})").fetchall()  # noqa: S608
        ]
    return [
        ("unique_id_l", "VARCHAR"),
        ("unique_id_r", "VARCHAR"),
        ("source_dataset_l", "VARCHAR"),
        ("source_dataset_r", "VARCHAR"),
        ("match_weight", "DOUBLE"),
        ("match_probability", "DOUBLE"),
        ("match_key", "VARCHAR"),
        ("pair_id", "UBIGINT"),
    ]


def _write_merged_inc_edges_file(
    con: duckdb.DuckDBPyConnection,
    inc_pq: Path,
    siblings: Sequence[Path],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    has_overlay: bool,
    has_rescored: bool,
    had_inc: bool,
    backup: _PersistBackupState | None = None,
) -> None:
    desc = _default_inc_edge_desc(con, siblings, inc_pq, had_inc=had_inc)
    col_names = [c for c, _ in desc]
    el = su.resolve_pair_id_col(col_names, "l") or "unique_id_l"
    er = su.resolve_pair_id_col(col_names, "r") or "unique_id_r"
    has_src = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c in col_names}
    allow_int = _overlay_fits_edge_id_types(con, desc, el, er, is_ms=is_ms, has_src=has_src) if has_overlay else True
    projs = ", ".join(
        _edge_overlay_col_expr(
            c, ct, uid_l_col=el, uid_r_col=er, is_ms=is_ms, has_src_cols=has_src, allow_int_uid=allow_int
        )
        for c, ct in desc
    )
    overlay_sql = f"SELECT {projs} FROM _fused_inc_edges_overlay o"  # noqa: S608
    prev_tmp = "_fused_inc_prev_edges"
    widen_cols = {el.lower(), er.lower(), "unique_id_l", "unique_id_r", "join_key_l", "join_key_r"}
    try:
        if had_inc:
            q_el, q_er = su.escape_identifier(el), su.escape_identifier(er)
            p_cols = ", ".join(f"p.{su.escape_identifier(c)}" for c in col_names)
            base_q = f"SELECT {p_cols} FROM read_parquet({su.sql_str(inc_pq.resolve())}) p"  # noqa: S608
            if has_rescored:
                base_q = f"{base_q} ANTI JOIN _fused_inc_rescored_uids r ON {_edge_rescored_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"
            if has_overlay:
                base_q = f"SELECT {p_cols} FROM ({base_q}) p ANTI JOIN _fused_inc_edges_overlay o ON {_edge_pair_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"  # noqa: S608
            con.execute(f"CREATE OR REPLACE TEMP TABLE {prev_tmp} AS {base_q}")
            prev_sel = ", ".join(
                f"CAST({su.escape_identifier(c)} AS VARCHAR) AS {su.escape_identifier(c)}"
                if (
                    c.lower() in widen_cols
                    and _is_int_sql_type(ct)
                    and (not allow_int or (is_ms and c.lower() in ("join_key_l", "join_key_r")))
                )
                else su.escape_identifier(c)
                for c, ct in desc
            )
            new_sql = f"SELECT {prev_sel} FROM {prev_tmp}"  # noqa: S608
            if has_overlay:
                new_sql = f"{new_sql} UNION ALL BY NAME {overlay_sql}"
        else:
            new_sql = overlay_sql
        if backup is not None:
            backup.stage_parquet(inc_pq)
        su.copy_parquet_atomic(con, new_sql, inc_pq)
    finally:
        su.drop_rel(con, prev_tmp)


def _sibling_scored_parquets(vd: Path) -> list[Path]:
    if not vd.is_dir():
        return []
    return [
        f
        for f in sorted(vd.glob("*.parquet"))
        if f.is_file() and f.name != "incremental_edges.parquet" and su.is_valid_parquet(f)
    ]


def _write_incremental_edges_parquet(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    model_version: str,
    cfg: Mapping[str, Any] | None,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    update_active: bool,
    has_overlay: bool,
    has_rescored: bool,
    backup: _PersistBackupState | None = None,
) -> None:
    vd = _find_version_scored_dir(store, model_version, cfg)
    inc_pq = vd / "incremental_edges.parquet"
    had_inc = inc_pq.is_file() and su.is_valid_parquet(inc_pq)
    siblings = _sibling_scored_parquets(vd)
    if not has_overlay and not had_inc and not (has_rescored and siblings):
        return
    vd.mkdir(parents=True, exist_ok=True)
    if backup is not None:
        backup.scored_dir = vd
    pruned = [
        _prune_touched_scored_parquet(
            con, sib, src_canon_map, is_ms=is_ms, has_overlay=has_overlay, has_rescored=has_rescored, backup=backup
        )
        for sib in siblings
    ]
    if has_overlay or had_inc:
        _write_merged_inc_edges_file(
            con,
            inc_pq,
            siblings,
            src_canon_map,
            is_ms=is_ms,
            has_overlay=has_overlay,
            has_rescored=has_rescored,
            had_inc=had_inc,
            backup=backup,
        )
    if has_overlay or had_inc or any(pruned):
        _mount_version_scored_views(con, store, vd, update_active=update_active)


def _persist_inmem_scored_edges(
    con: duckdb.DuckDBPyConnection,
    model_version: str,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    update_active: bool,
    has_overlay: bool,
    has_rescored: bool,
) -> None:
    target_tbl = f"scored_{canonical_model_version_id(model_version)}"
    if not _table_exists(con, target_tbl):
        if not has_overlay:
            return
        con.execute(
            f"CREATE TABLE {su.escape_identifier(target_tbl)} (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
    _append_edges_to_physical_table(
        con, target_tbl, src_canon_map, is_ms=is_ms, has_overlay=has_overlay, has_rescored=has_rescored
    )
    if update_active and not _table_exists(con, "scored_pairs"):
        con.execute(f'CREATE OR REPLACE VIEW "scored_pairs" AS {su.project_select_sql(con, target_tbl)}')


def _nonempty_temp_table(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    if not _table_exists(con, name):
        return False
    row = con.execute(f"SELECT 1 FROM {su.escape_identifier(name)} LIMIT 1").fetchone()  # noqa: S608
    return row is not None


def _persist_incremental_scored_edges(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    existing_edges_table: str,
    model_version: str,
    cfg: Mapping[str, Any] | None,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    update_active: bool,
    backup: _PersistBackupState | None = None,
) -> None:
    has_overlay = _nonempty_temp_table(con, "_fused_inc_edges_overlay")
    has_rescored = _nonempty_temp_table(con, "_fused_inc_rescored_uids")
    if not has_overlay and not has_rescored:
        su.drop_rel(con, "_fused_inc_edges_overlay")
        su.drop_rel(con, "_fused_inc_rescored_uids")
        return
    try:
        phys_tables = {
            str(r[0])
            for r in con.execute("SELECT table_name FROM duckdb_tables() WHERE schema_name = 'main'").fetchall()
        }
        ver_cands = [f"scored_{v}" for v in version_variants(model_version)]
        phys_targets = [
            t
            for t in dict.fromkeys([*ver_cands, *((existing_edges_table, "scored_pairs") if update_active else ())])
            if t in phys_tables
        ]
        if phys_targets:
            for pt in phys_targets:
                _append_edges_to_physical_table(
                    con, pt, src_canon_map, is_ms=is_ms, has_overlay=has_overlay, has_rescored=has_rescored
                )
            return
        if existing_edges_table not in {"scored_pairs", *ver_cands}:
            return
        if not getattr(store, "in_memory", True) and hasattr(store, "pairs_dir"):
            _write_incremental_edges_parquet(
                con,
                store,
                model_version,
                cfg,
                src_canon_map,
                is_ms=is_ms,
                update_active=update_active,
                has_overlay=has_overlay,
                has_rescored=has_rescored,
                backup=backup,
            )
            return
        _persist_inmem_scored_edges(
            con,
            model_version,
            src_canon_map,
            is_ms=is_ms,
            update_active=update_active,
            has_overlay=has_overlay,
            has_rescored=has_rescored,
        )
    finally:
        su.drop_rel(con, "_fused_inc_edges_overlay")
        su.drop_rel(con, "_fused_inc_rescored_uids")
