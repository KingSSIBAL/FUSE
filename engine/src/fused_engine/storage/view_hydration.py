"""Parquet view hydration and blocking-hash scored-view synchronization for :memory: DuckDB."""

from __future__ import annotations

import logging
from contextlib import closing, nullcontext, suppress
from typing import TYPE_CHECKING, Any

import duckdb

from fused_engine.sqlutil import (
    build_source_view_select_sql,
    drop_rel,
    escape_identifier,
    resolve_source_column_mapping,
    sql_str,
)
from fused_engine.storage.models import canonical_model_version_id
from fused_engine.storage.pair_discovery import _is_duckdb_view, _scored_bases, _valid_pqs, _ver_key

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)


def _mount_view(con: duckdb.DuckDBPyConnection, name: str, select_sql: str, mounted: list[str] | None = None) -> None:
    with suppress(duckdb.CatalogException):
        con.execute(f"DROP TABLE IF EXISTS {escape_identifier(name)}")
    con.execute(f"CREATE OR REPLACE VIEW {escape_identifier(name)} AS {select_sql}")
    if mounted is not None and name not in mounted:
        mounted.append(name)


def _try_mount_view(
    con: duckdb.DuckDBPyConnection, name: str, select_sql: str, artifact: Path, mounted: list[str]
) -> bool:
    try:
        _mount_view(con, name, select_sql, mounted)
        return True
    except duckdb.ConnectionException:
        raise
    except Exception as exc:
        logger.warning(
            "Failed to hydrate view %s from %s: %s",
            name,
            artifact,
            exc,
            extra={"structured_data": {"view": name, "artifact": str(artifact)}},
        )
        return False


def _sync_active_view(
    con: duckdb.DuckDBPyConnection, name: str, chosen_sql: str | None, artifact: Path, mounted: list[str]
) -> None:
    if chosen_sql:
        _try_mount_view(con, name, chosen_sql, artifact, mounted)
        return
    try:
        drop_rel(con, name)
    except duckdb.ConnectionException:
        raise
    except Exception as exc:
        logger.warning(
            "Failed to drop stale %s view in %s: %s",
            name,
            artifact,
            exc,
            extra={"structured_data": {"view": name, "artifact": str(artifact)}},
        )


def _record_hydrated_view(store: Any, view_name: str) -> None:
    if isinstance(views := getattr(store, "_hydrated_views", None), set):
        with getattr(store, "_lock", nullcontext()):
            views.add(view_name)


def _warn_missing_configured_sources(cfg_srcs: list[dict[str, Any]], mounted: list[str]) -> None:
    mounted_set = set(mounted)
    for src in cfg_srcs:
        sname = str(src.get("name") or "").strip()
        if not sname:
            continue
        vn = sname if sname.startswith("src_") else f"src_{sname}"
        if vn not in mounted_set:
            artifact = str(src.get("parquet_path") or src.get("path") or f"sources/{sname}.parquet")
            logger.warning(
                "Configured source view %s could not be hydrated from %s",
                vn,
                artifact,
                extra={"structured_data": {"view": vn, "artifact": artifact, "reason": "missing_or_corrupt"}},
            )


def _hydrate_sources(tc: duckdb.DuckDBPyConnection, sdir: Path, cfg: dict[str, Any], mounted: list[str]) -> None:
    cfg_srcs = [s for s in (cfg.get("sources") or []) if isinstance(s, dict)]
    for pq_f in sorted(_valid_pqs(sdir)):
        vn = pq_f.stem if pq_f.stem.startswith("src_") else f"src_{pq_f.stem}"
        rpq = pq_f.resolve()
        try:
            cols = [str(r[0]) for r in tc.execute(f"DESCRIBE SELECT * FROM read_parquet({sql_str(rpq)})").fetchall()]  # noqa: S608
            cmap = resolve_source_column_mapping(cfg_srcs, pq_f.stem, cols)
            select_sql = build_source_view_select_sql(rpq, cols, cmap)
            _mount_view(tc, vn, select_sql, mounted)
        except duckdb.ConnectionException:
            raise
        except Exception as exc:
            logger.warning(
                "Failed to hydrate source view %s from %s: %s",
                vn,
                rpq,
                exc,
                extra={"structured_data": {"view": vn, "artifact": str(rpq)}},
            )
    _warn_missing_configured_sources(cfg_srcs, mounted)


def _active_ver(cfg: dict[str, Any]) -> str:
    raw_av = str(cfg.get("active_model_version") or "").strip()
    return canonical_model_version_id(raw_av) if raw_av else ""


def _bind_ver(by_ver: dict[str, str], prefix: str, d: str, sql: str) -> None:
    if d.isascii() and d.isdigit():
        by_ver.setdefault(f"{prefix}v{int(d)}", sql)
        by_ver.setdefault(f"{prefix}v{int(d):04d}", sql)


def _hydrate_cache(
    tc: duckdb.DuckDBPyConnection, cdir: Path, cfg: dict[str, Any], mounted: list[str], store: Any
) -> None:
    by_ver: dict[str, str] = {}
    last_cs = ""
    av = _active_ver(cfg)
    for pq_f in sorted(_valid_pqs(cdir), key=_ver_key):
        rpq = pq_f.resolve()
        sql = f"SELECT * FROM read_parquet({sql_str(rpq)})"  # noqa: S608
        if pq_f.stem == "clusters":
            by_ver["clusters"] = sql
        elif _try_mount_view(tc, pq_f.stem, sql, rpq, mounted):
            by_ver[pq_f.stem] = sql
            if pq_f.stem.startswith("clusters_v"):
                last_cs = sql
                _bind_ver(by_ver, "clusters_", pq_f.stem[10:], sql)
    has_v = any(k.startswith("clusters_v") for k in by_ver)
    chosen = by_ver.get(f"clusters_{av}") if av else None
    if not chosen and (not av or not has_v):
        chosen = by_ver.get("clusters") or last_cs
    store.clear_table_counts("clusters")
    _sync_active_view(tc, "clusters", chosen, cdir, mounted)


def _drop_stale_scored_views(tc: duckdb.DuckDBPyConnection, keep_views: set[str], pdir: Path) -> set[str]:
    rows = tc.execute(
        "SELECT view_name FROM duckdb_views() WHERE schema_name = 'main' AND regexp_matches(view_name, '^scored_v[0-9]+$')"
    ).fetchall()
    dropped: set[str] = set()
    for (vname,) in rows:
        vn = str(vname)
        if vn not in keep_views:
            _sync_active_view(tc, vn, None, pdir, [])
            dropped.add(vn)
    return dropped


def _mount_scored_version_dirs(
    tc: duckdb.DuckDBPyConnection, pdir: Path, cfg: dict[str, Any], mounted: list[str]
) -> tuple[str | None, set[str]]:
    sdirs = (
        [p for b in _scored_bases(pdir, cfg.get("active_blocking_hash")) for p in b.iterdir() if p.is_dir()]
        if pdir.is_dir()
        else []
    )
    by_ver: dict[str, str] = {}
    mounted_vers: set[str] = set()
    last_ss, has_v, av = "", False, _active_ver(cfg)
    for vd in sorted(sdirs, key=_ver_key):
        vname = f"scored_{vd.name}"
        if (vf := sorted(_valid_pqs(vd))) and _try_mount_view(
            tc,
            vname,
            sql := f"SELECT * FROM read_parquet([{', '.join(sql_str(p.resolve()) for p in vf)}], union_by_name=true)",  # noqa: S608
            vd,
            mounted,
        ):
            mounted_vers.add(vname)
            by_ver[vd.name] = by_ver[canonical_model_version_id(vd.name)] = last_ss = sql
            if (d := vd.name.removeprefix("v")).isascii() and d.isdigit():
                has_v = True
                _bind_ver(by_ver, "", d, sql)
    chosen = by_ver.get(av) if av else None
    if not chosen and (not av or not has_v):
        chosen = last_ss
    return chosen or None, mounted_vers


def _hydrate_pairs(
    tc: duckdb.DuckDBPyConnection, pdir: Path, cfg: dict[str, Any], mounted: list[str], store: Any
) -> None:
    chosen, mounted_vers = _mount_scored_version_dirs(tc, pdir, cfg, mounted)
    _drop_stale_scored_views(tc, mounted_vers, pdir)
    store.clear_table_counts("scored_pairs")
    _sync_active_view(tc, "scored_pairs", chosen, pdir, mounted)


def sync_scored_views_for_blocking_hash(store: Any) -> None:
    if getattr(store, "in_memory", True) or getattr(store, "_duckdb_con", None) is None:
        return
    pdir, cfg, mounted = store.pairs_dir, _read_hydration_config(store), list[str]()
    with closing(store.get_duckdb_cursor()) as tc:
        chosen, mounted_vers = _mount_scored_version_dirs(tc, pdir, cfg, mounted)
        dropped = _drop_stale_scored_views(tc, mounted_vers, pdir)
        if chosen:
            _sync_active_view(tc, "scored_pairs", chosen, pdir, mounted)
        elif _is_duckdb_view(tc, "scored_pairs"):
            _sync_active_view(tc, "scored_pairs", None, pdir, mounted)
            dropped.add("scored_pairs")
    store.clear_table_counts("scored_pairs")
    if isinstance(views := getattr(store, "_hydrated_views", None), set):
        with getattr(store, "_lock", nullcontext()):
            views.difference_update(dropped)
            views.update(mounted)


def _read_hydration_config(store: Any) -> dict[str, Any]:
    if (
        getattr(store, "_config_cache", None) is None
        and not getattr(store, "in_memory", False)
        and not store.sqlite_path.is_file()
    ):
        return {}
    try:
        return dict(store.read_config() or {})
    except Exception as exc:
        logger.warning(
            "Failed to read project config from %s during view hydration: %s",
            store.sqlite_path,
            exc,
            extra={"structured_data": {"artifact": str(store.sqlite_path)}},
        )
        return {}


def hydrate_views(store: Any, con: duckdb.DuckDBPyConnection | None = None) -> list[str]:
    if store.in_memory:
        return []
    if con is None and store._duckdb_con is None:
        store.get_duckdb_connection()
        with getattr(store, "_lock", nullcontext()):
            return list(getattr(store, "_hydrated_views", []))
    mounted: list[str] = []
    cfg = _read_hydration_config(store)
    with nullcontext(con) if con is not None else closing(store.get_duckdb_cursor()) as tc:
        if store.sources_dir.is_dir():
            _hydrate_sources(tc, store.sources_dir, cfg, mounted)
        if store.cache_dir.is_dir():
            _hydrate_cache(tc, store.cache_dir, cfg, mounted, store)
        if store.pairs_dir.is_dir():
            _hydrate_pairs(tc, store.pairs_dir, cfg, mounted, store)
    with getattr(store, "_lock", nullcontext()):
        store._hydrated_views = set(mounted)
    return mounted
