"""Shared UID/source normalization, SQL builders, and entity-table discovery for incremental clustering."""

from __future__ import annotations

import contextlib
import math
import uuid
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sqlalchemy import select

from fused_engine import sqlutil as su
from fused_engine.storage.models import ModelVersion, canonical_model_version_id

if TYPE_CHECKING:
    import duckdb

    from fused_engine.storage.store import ProjectStore

_META_RECORD_COLS: frozenset[str] = frozenset(
    {
        "unique_id",
        "id",
        "__row",
        "source_dataset",
        "candidate_links",
        "cluster",
        "cluster_id",
        "__fuse_truth_cluster",
        "ground_truth",
        "rec_id",
        "__raw_rec_id",
    }
)


def _finite_match_weight(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if not isinstance(raw, (int, float, str)):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _match_weight_to_prob(mw: float) -> float:
    if not math.isfinite(mw):
        raise ValueError("match_weight must be finite")
    if mw >= 0.0:
        return 1.0 / (1.0 + math.pow(2.0, -mw)) if mw < 1075.0 else 1.0
    if mw <= -1024.0:
        return 0.0
    t = math.pow(2.0, mw)
    return t / (1.0 + t)


def _strip_src_pfx(name: str) -> str:
    s = su.unquote_identifier(name)
    if s[:5].lower() == "norm_":
        s = s[5:]
    if s[:4].lower() == "src_":
        s = s[4:]
    return s


def _lower_pfx(uid: str, *, is_ms: bool = True, source_canon_map: Mapping[str, str] | None = None) -> str:
    if ":" not in uid:
        return uid
    pfx, rest = uid.split(":", 1)
    pfx_clean = pfx.strip()
    stripped = _strip_src_pfx(pfx_clean)
    s_low = stripped.lower()
    has_tbl_pfx = s_low != pfx_clean.lower()
    canon_val: str | None = None
    in_map = False
    if source_canon_map:
        canon_val = source_canon_map.get(s_low) or next(
            (v for k, v in source_canon_map.items() if k.lower() == s_low), None
        )
        in_map = canon_val is not None or any(v.lower() == s_low for v in source_canon_map.values())
    if not is_ms and not (has_tbl_pfx or in_map):
        return uid
    return f"{(canon_val or stripped).lower()}:{rest}"


def _normalize_uid_col_sql(
    col_expr: str, source_canon_map: Mapping[str, str] | None = None, *, lower_pfx: bool = False, is_ms: bool = False
) -> str:
    u_str = f"CAST({col_expr} AS VARCHAR)"
    pfx, rest = f"split_part({u_str}, ':', 1)", f"substr({u_str}, strpos({u_str}, ':') + 1)"
    c_pfx = su.canon_src_sql(pfx, source_canon_map, lower=lower_pfx, default_empty=None)
    if lower_pfx and is_ms:
        return f"CASE WHEN strpos({u_str}, ':') > 0 THEN ({c_pfx} || ':' || {rest}) ELSE {u_str} END"
    has_tbl_pfx = f"regexp_matches(LOWER(TRIM({pfx})), '^(?:norm_|src_|input_)')"
    if source_canon_map:
        keys = sorted({k.lower() for k in source_canon_map} | {v.lower() for v in source_canon_map.values()})
        in_map = f"LOWER({c_pfx}) IN ({', '.join(su.sql_str(k) for k in keys)})"
    else:
        in_map = "FALSE"
    return f"CASE WHEN strpos({u_str}, ':') > 0 AND ({has_tbl_pfx} OR {in_map}) THEN ({c_pfx} || ':' || {rest}) ELSE {u_str} END"


def _qualify_uid_sql(
    col_expr: str,
    src_expr: str,
    source_canon_map: Mapping[str, str] | None = None,
    *,
    lower_pfx: bool = False,
    is_ms: bool = True,
    strip_same_src_pfx: bool = True,
) -> str:
    u_str = f"CAST({col_expr} AS VARCHAR)"
    c_src = su.canon_src_sql(src_expr, source_canon_map, lower=lower_pfx, default_empty=None)
    null_case = _normalize_uid_col_sql(col_expr, source_canon_map, lower_pfx=lower_pfx, is_ms=is_ms)
    if not strip_same_src_pfx:
        return f"CASE WHEN {src_expr} IS NULL OR TRIM(CAST({src_expr} AS VARCHAR)) = '' THEN {null_case} ELSE ({c_src} || ':' || {u_str}) END"
    pfx = f"split_part({u_str}, ':', 1)"
    rest = f"substr({u_str}, strpos({u_str}, ':') + 1)"
    c_pfx = su.canon_src_sql(pfx, source_canon_map, lower=lower_pfx, default_empty=None)
    return f"CASE WHEN {src_expr} IS NULL OR TRIM(CAST({src_expr} AS VARCHAR)) = '' THEN {null_case} WHEN strpos({u_str}, ':') > 0 AND LOWER({c_pfx}) = LOWER({c_src}) THEN ({c_src} || ':' || {rest}) ELSE ({c_src} || ':' || {u_str}) END"


def _configured_uid_cols(cfg: Mapping[str, Any] | None) -> tuple[str, ...]:
    if not isinstance(cfg, Mapping):
        return ()
    cols: list[str] = []
    if isinstance(top := cfg.get("unique_id_column_name"), str) and top.strip():
        cols.append(top.strip())
    for s in cfg.get("sources") or ():
        if isinstance(s, Mapping) and isinstance(u := s.get("unique_id_col"), str) and u.strip():
            cols.append(u.strip())
    return tuple(dict.fromkeys(cols))


def _configured_source_uid_map(cfg: Mapping[str, Any] | None) -> dict[str, str]:
    if not isinstance(cfg, Mapping):
        return {}
    out: dict[str, str] = {}
    for s in cfg.get("sources") or ():
        if isinstance(s, Mapping) and isinstance(u := s.get("unique_id_col"), str) and (us := u.strip()):
            for k in ("name", "alias", "table"):
                if isinstance(sn := s.get(k), str) and sn.strip():
                    out[_strip_src_pfx(sn.strip()).lower()] = us
    return out


def _configured_source_canon_map(cfg: Mapping[str, Any] | None) -> dict[str, str]:
    if not isinstance(cfg, Mapping):
        return {}
    out: dict[str, str] = {}
    for s in cfg.get("sources") or ():
        if isinstance(s, Mapping):
            names = [
                _strip_src_pfx(sn.strip())
                for k in ("name", "alias", "table")
                if isinstance(sn := s.get(k), str) and sn.strip()
            ]
            if names:
                for n in names:
                    out.setdefault(n.lower(), names[0])
    return out


def _ci_get(d: Mapping[str, Any], *keys: str) -> Any:
    for k in keys:
        if (v := d.get(k)) is not None and (not isinstance(v, str) or v.strip() != ""):
            return v
    lmap = {str(dk).lower(): dv for dk, dv in d.items()}
    for k in keys:
        if (v := lmap.get(k.lower())) is not None and (not isinstance(v, str) or v.strip() != ""):
            return v
    return None


def _lookup_src_uid_ci(source_uid_map: Mapping[str, str] | None, src_canon: str, src_stripped: str) -> str | None:
    if not source_uid_map or not src_canon:
        return None
    for cand in (src_canon.lower(), src_stripped.lower()):
        if (
            hit := source_uid_map.get(cand)
            or next((v for k, v in source_uid_map.items() if str(k).lower() == cand), None)
        ) is not None:
            return hit
    return None


def _record_uid_order(
    rec: Mapping[str, Any],
    uid_cols: Sequence[str] | str | None = None,
    source_uid_map: Mapping[str, str] | None = None,
    source_canon_map: Mapping[str, str] | None = None,
) -> tuple[tuple[str, ...], str | None]:
    extra = (uid_cols,) if isinstance(uid_cols, str) else tuple(uid_cols or ())
    src_raw = _ci_get(rec, "source_dataset")
    src_stripped = _strip_src_pfx(str(src_raw).strip()) if src_raw is not None and str(src_raw).strip() else ""
    src_canon = (source_canon_map.get(src_stripped.lower()) if source_canon_map else None) or src_stripped
    src_uid = _lookup_src_uid_ci(source_uid_map, src_canon, src_stripped)
    all_src_pks = {v.lower() for v in source_uid_map.values()} if source_uid_map else set()
    foreign_pks = (all_src_pks - {src_uid.lower()}) if src_uid else (all_src_pks if src_canon else set())
    non_foreign = tuple(
        k for k in extra if k.lower() not in foreign_pks and (not src_uid or k.lower() != src_uid.lower())
    )
    foreign = tuple(k for k in extra if k.lower() in foreign_pks)
    if src_uid:
        keys: tuple[str, ...] = (src_uid, "unique_id", *non_foreign, "id", *foreign)
    elif src_canon and foreign_pks:
        keys = (*non_foreign, "unique_id", "id", *foreign)
    elif all_src_pks:
        keys = ("unique_id", *extra, "id")
    else:
        keys = (*extra, "unique_id", "id")
    return tuple(dict.fromkeys(k for k in keys if k)), src_uid


def _extract_uid(
    rec: dict[str, Any],
    uid_cols: Sequence[str] | str | None = None,
    *,
    source_uid_map: Mapping[str, str] | None = None,
    source_canon_map: Mapping[str, str] | None = None,
) -> str | None:
    cand_keys, _ = _record_uid_order(rec, uid_cols, source_uid_map, source_canon_map)
    lmap: dict[str, Any] | None = None
    for k in cand_keys:
        if not k:
            continue
        if (v := rec.get(k)) is not None:
            return str(v)
        if lmap is None:
            lmap = {str(rk).lower(): rv for rk, rv in rec.items()}
        if (v := lmap.get(k.lower())) is not None:
            return str(v)
    return None


def _register_arrow_temp_table(
    con: duckdb.DuckDBPyConnection, table_name: str, data: dict[str, list[Any]], schema: pa.Schema
) -> None:
    v_name = f"{table_name}_arrow_{uuid.uuid4().hex[:8]}"
    con.register(v_name, pa.Table.from_pydict(data, schema=schema))
    try:
        cols = ", ".join(su.escape_identifier(f.name) for f in schema)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(table_name)} AS SELECT {cols} FROM {su.escape_identifier(v_name)}"  # noqa: S608
        )
    finally:
        with contextlib.suppress(Exception):
            con.unregister(v_name)


def _check_con_cancelled(con: duckdb.DuckDBPyConnection) -> None:
    if (ctx := getattr(con, "_ctx", None)) is not None and callable(chk := getattr(ctx, "check_cancelled", None)):
        chk()


def _table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    _check_con_cancelled(con)
    return su.table_exists(con, name)


def _clusters_uid_sql(
    cl_cols: set[str],
    alias: str = "",
    *,
    is_ms: bool = False,
    source_canon_map: Mapping[str, str] | None = None,
    lower_pfx: bool = False,
    uid_col: str = "unique_id",
) -> str:
    pfx = f"{alias}." if alias else ""
    q_uid = f"{pfx}{su.escape_identifier(uid_col)}"
    if "source_dataset" in cl_cols:
        return _qualify_uid_sql(q_uid, f"{pfx}source_dataset", source_canon_map, lower_pfx=lower_pfx, is_ms=True)
    if is_ms or source_canon_map:
        return _normalize_uid_col_sql(q_uid, source_canon_map, lower_pfx=lower_pfx, is_ms=is_ms)
    return f"CAST({q_uid} AS VARCHAR)"


def _qualify_uid(
    raw_uid: str, source_dataset: Any, is_ms: bool, source_canon_map: Mapping[str, str] | None = None
) -> str:
    if not is_ms:
        return raw_uid
    if source_dataset is not None and (s := str(source_dataset).strip()) != "":
        raw_canon = _strip_src_pfx(s)
        canon = source_canon_map.get(raw_canon.lower(), raw_canon) if source_canon_map else raw_canon
        if ":" in raw_uid:
            src_part, rest = raw_uid.split(":", 1)
            sp_canon = _strip_src_pfx(src_part)
            sp_mapped = source_canon_map.get(sp_canon.lower(), sp_canon) if source_canon_map else sp_canon
            if sp_mapped.lower() in {canon.lower(), raw_canon.lower()}:
                return f"{canon}:{rest}"
        return f"{canon}:{raw_uid}"
    if ":" in raw_uid:
        src_part, rest = raw_uid.split(":", 1)
        sp_stripped = _strip_src_pfx(src_part)
        has_tbl_pfx = sp_stripped != su.unquote_identifier(src_part)
        if has_tbl_pfx or (source_canon_map and sp_stripped.lower() in source_canon_map):
            canon = source_canon_map.get(sp_stripped.lower(), sp_stripped) if source_canon_map else sp_stripped
            return f"{canon}:{rest}"
    return raw_uid


def _uid_cmp_key(uid: str, *, is_ms: bool, src_canon_map: Mapping[str, str] | None) -> str:
    return _lower_pfx(uid, is_ms=is_ms, source_canon_map=src_canon_map) if (is_ms or src_canon_map) else uid


def _resolved_target_uid(lnk: Mapping[str, Any], is_ms: bool, source_canon_map: Mapping[str, str] | None) -> str | None:
    if (raw_t := lnk.get("target_uid")) is None:
        return None
    t_str = str(raw_t)
    if is_ms or source_canon_map:
        return _qualify_uid(t_str, _ci_get(lnk, "target_source_dataset", "source_dataset"), True, source_canon_map)
    return t_str


def _is_cross_source_pair(u: str, v: str) -> bool:
    if ":" not in u or ":" not in v:
        return True
    return u.split(":", 1)[0].lower() != v.split(":", 1)[0].lower()


def _bare_from_qualified(qual_u: str, canon_src: str, raw_u: str, *, is_ms: bool) -> str:
    if is_ms and ":" in qual_u:
        pfx, rest = qual_u.split(":", 1)
        if pfx.lower() == canon_src.lower():
            return rest
    return raw_u


def _bridge_src_and_bare_uid(
    uid: str, rec: Mapping[str, Any], src_canon_map: Mapping[str, str], *, is_ms: bool
) -> tuple[str, str]:
    rec_src = _ci_get(rec, "source_dataset")
    fallback = uid.split(":", 1)[0] if (is_ms and ":" in uid) else "delta"
    raw_src = _strip_src_pfx(str(rec_src if rec_src is not None else fallback).strip() or "delta")
    canon_src = src_canon_map.get(raw_src.lower(), raw_src)
    return canon_src, _bare_from_qualified(uid, canon_src, uid, is_ms=is_ms)


def _discover_existing_entity_tables(
    con: duckdb.DuckDBPyConnection, store: ProjectStore | None, cfg: Mapping[str, Any] | None = None
) -> list[str]:
    _check_con_cancelled(con)
    tables: list[str] = []
    eff_cfg = (
        cfg
        if cfg is not None
        else (store.read_config() if (store is not None and hasattr(store, "read_config")) else None)
    )
    if eff_cfg is not None:
        tables.extend(
            t for t in su.resolve_input_tables(con, {**eff_cfg, "_skip_delta_union": True}).values() if t not in tables
        )
        for s in eff_cfg.get("sources") or ():
            if not isinstance(s, Mapping):
                continue
            sn = str(s.get("name") or "").strip()
            raw_t = str(s.get("table") or "").strip()
            cands = [c for c in (f"norm_{sn}" if sn else "", f"src_{sn}" if sn else "", raw_t, sn) if c]
            if not any(c in tables for c in cands) and (
                hit := next((c for c in cands if su.table_exists(con, c)), None)
            ):
                tables.append(hit)
    names = [
        str(r[0])
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' AND (LOWER(table_name) LIKE 'norm_%' OR LOWER(table_name) LIKE 'src_%')"
        ).fetchall()
    ]
    norm_bases = {_strip_src_pfx(t).lower() for t in names if t.lower().startswith("norm_")}
    tables.extend(t for t in names if t.lower().startswith("norm_") and t not in tables)
    tables.extend(
        t
        for t in names
        if t.lower().startswith("src_") and _strip_src_pfx(t).lower() not in norm_bases and t not in tables
    )
    return tables


def _effective_source_canon_map(
    con: duckdb.DuckDBPyConnection, store: ProjectStore | None, cfg: Mapping[str, Any] | None = None
) -> dict[str, str]:
    eff_cfg = (
        cfg
        if cfg is not None
        else (store.read_config() if (store is not None and hasattr(store, "read_config")) else None)
    )
    eff_canon: dict[str, str] = {}
    tbl_src_map = (
        {tbl.lower(): src for src, tbl in su.resolve_input_tables(con, eff_cfg).items() if tbl} if eff_cfg else {}
    )
    for tbl in _discover_existing_entity_tables(con, store, eff_cfg):
        raw_src = _strip_src_pfx(tbl_src_map.get(tbl.lower()) or tbl)
        eff_canon.setdefault(raw_src.lower(), raw_src)
        eff_canon.setdefault(_strip_src_pfx(tbl).lower(), raw_src)
    eff_canon.update(_configured_source_canon_map(eff_cfg))
    return eff_canon


def _has_multisource_edges(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore | None,
    cfg: Mapping[str, Any],
    existing_edges_table: str,
    *,
    explicit_single_dedupe: bool,
) -> bool:
    if not _table_exists(con, existing_edges_table):
        return False
    edge_cols = {c.lower() for c in su.describe_cols(con, existing_edges_table)}
    if not ({"source_dataset_l", "source_dataset_r"} <= edge_cols):
        return False
    q_ed = su.escape_identifier(existing_edges_table)
    src_canon_map = _effective_source_canon_map(con, store, cfg)
    cl_expr = su.canon_src_sql("source_dataset_l", src_canon_map)
    cr_expr = su.canon_src_sql("source_dataset_r", src_canon_map)
    if con.execute(f"SELECT 1 FROM {q_ed} WHERE {cl_expr} != {cr_expr} LIMIT 1").fetchone() is not None:  # noqa: S608
        return True
    if explicit_single_dedupe:
        return False
    return (
        con.execute(
            f"SELECT 1 FROM {q_ed} WHERE {cl_expr} != (SELECT {cl_expr} FROM {q_ed} LIMIT 1) LIMIT 1"  # noqa: S608
        ).fetchone()
        is not None
    )


def _read_store_cfg(store: ProjectStore | None) -> dict[str, Any]:
    if store is not None and hasattr(store, "read_config"):
        return dict(store.read_config() or {})
    return {}


def _detect_multisource(
    con: duckdb.DuckDBPyConnection, store: ProjectStore | None, clusters_table: str, existing_edges_table: str
) -> bool:
    cfg = _read_store_cfg(store)
    sources = cfg.get("sources") or []
    eff_lt = su.resolve_link_type(cfg, len(sources)) if (cfg and sources) else None
    explicit_single_dedupe = eff_lt == "dedupe_only"
    if _table_exists(con, clusters_table):
        cl_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
        if "source_dataset" in cl_cols:
            return True
        if (
            not explicit_single_dedupe
            and con.execute(
                f"SELECT 1 FROM {su.escape_identifier(clusters_table)} WHERE strpos(CAST(unique_id AS VARCHAR), ':') > 0 LIMIT 1"  # noqa: S608
            ).fetchone()
            is not None
        ):
            return True
    if eff_lt is not None and eff_lt != "dedupe_only" and len(sources) > 1:
        return True
    return _has_multisource_edges(con, store, cfg, existing_edges_table, explicit_single_dedupe=explicit_single_dedupe)


def _resolve_active_model_version(store: ProjectStore | None) -> str | None:
    if store is not None and hasattr(store, "get_sqlite_session"):
        with contextlib.suppress(Exception), store.get_sqlite_session() as sess:
            if (mv := sess.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))) is not None:
                return str(mv.version)
    if store is not None and hasattr(store, "read_config"):
        with contextlib.suppress(Exception):
            if raw := str((store.read_config() or {}).get("active_model_version") or "").strip():
                return raw
    return None


def _should_mount_active_clusters(
    store: ProjectStore | None, clusters_table: str, model_version: str | None = None
) -> bool:
    if clusters_table == "clusters":
        return True
    if (active_ver := _resolve_active_model_version(store)) is None:
        return True
    target_ver = model_version or clusters_table.removeprefix("clusters_")
    return canonical_model_version_id(target_ver) == canonical_model_version_id(active_ver)
