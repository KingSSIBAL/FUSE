"""ProjectStore metadata operations: config cache, table counts, model lookup, and cache invalidation."""

from __future__ import annotations

import copy
import logging
from contextlib import closing
from typing import Any

from sqlalchemy import delete
from sqlalchemy.exc import OperationalError

from fused_engine.sqlutil import drop_rel, invalidate_tf_cache
from fused_engine.storage.database import _normalize_source_entries, retriable_uow
from fused_engine.storage.models import BlockingCache, Meta, ModelVersion, _utc_now, resolve_model_version
from fused_engine.storage.staleness import DEFAULT_STALE_REASONS
from fused_engine.storage.store_bootstrap import _is_missing_sqlite_table, _new_meta
from fused_engine.storage.view_hydration import sync_scored_views_for_blocking_hash

logger = logging.getLogger(__name__)


def get_active_or_latest_model(store: Any, version: str | int | None = None) -> ModelVersion | None:
    store._ensure_open()
    if not store.in_memory and not store.sqlite_path.is_file():
        return None
    try:
        with store.get_sqlite_session() as s:
            vs = str(version).strip() if version is not None else ""
            if vs:
                return resolve_model_version(s, vs)
            cfg_av: str | None = None
            if (meta := s.get(Meta, 1)) is not None and isinstance(meta.draft_config_json, dict):
                cfg_av = str(meta.draft_config_json.get("active_model_version") or "").strip() or None
            return resolve_model_version(s, None, fallback_active=True, cfg_active_version=cfg_av)
    except OperationalError as exc:
        if _is_missing_sqlite_table(exc):
            return None
        raise


def update_table_count(store: Any, table_name: str, row_count: int) -> None:
    rc = int(row_count)

    @retriable_uow()
    def _save() -> None:
        with store.uow() as s:
            if (meta := s.get(Meta, 1)) is not None:
                counts = dict(meta.table_counts_json or {})
                if counts.get(table_name) != rc:
                    counts[table_name] = rc
                    meta.table_counts_json = counts
                    meta.updated_at = _utc_now()
                    s.add(meta)

    with store._sqlite_lock, store._lock:
        store._ensure_open()
        if store._table_counts_cache.get(table_name) == rc:
            return
        if not store.in_memory and not store.sqlite_path.is_file():
            store._table_counts_cache[table_name] = rc
            return
        try:
            _save()
        except OperationalError as exc:
            if not _is_missing_sqlite_table(exc):
                raise
            logger.debug("Skipping SQLite table_counts persist for uninitialized store (%s): %s", table_name, exc)
        store._table_counts_cache[table_name] = rc


@retriable_uow()
def _clear_table_counts_in_db(store: Any, table_names: tuple[str, ...]) -> None:
    with store.uow() as s:
        if (meta := s.get(Meta, 1)) is not None and isinstance(meta.table_counts_json, dict):
            counts = dict(meta.table_counts_json)
            if any(k in counts for k in table_names):
                for k in table_names:
                    counts.pop(k, None)
                meta.table_counts_json = counts
                meta.updated_at = _utc_now()
                s.add(meta)


def clear_table_counts(store: Any, *table_names: str) -> None:
    if not table_names:
        return
    with store._sqlite_lock, store._lock:
        store._ensure_open()
        had_cached = any(k in store._table_counts_cache for k in table_names)
        if (had_cached or not store._table_counts_loaded) and (store.in_memory or store.sqlite_path.is_file()):
            try:
                _clear_table_counts_in_db(store, table_names)
            except OperationalError as exc:
                if not _is_missing_sqlite_table(exc):
                    raise
                logger.debug("Skipping SQLite table_counts clear for uninitialized store: %s", exc)
        for k in table_names:
            store._table_counts_cache.pop(k, None)


def get_table_counts(store: Any) -> dict[str, int]:
    with store._lock:
        store._ensure_open()
        if store._table_counts_loaded:
            return dict(store._table_counts_cache)
        if not store.in_memory and not store.sqlite_path.is_file():
            return dict(store._table_counts_cache)
        try:
            with store.get_sqlite_session() as s:
                m = s.get(Meta, 1)
                loaded = (
                    {k: int(v) for k, v in m.table_counts_json.items()}
                    if m and isinstance(m.table_counts_json, dict)
                    else {}
                )
        except OperationalError as exc:
            if not _is_missing_sqlite_table(exc):
                raise
            return dict(store._table_counts_cache)
        store._table_counts_cache = {**loaded, **store._table_counts_cache}
        store._table_counts_loaded = True
        return dict(store._table_counts_cache)


def get_table_count(store: Any, table_name: str) -> int | None:
    with store._lock:
        if table_name in store._table_counts_cache or store._table_counts_loaded:
            val = store._table_counts_cache.get(table_name)
            return int(val) if val is not None else None
    return get_table_counts(store).get(table_name)


def _unlink_cache_glob(store: Any, pattern: str) -> set[str]:
    stems: set[str] = set()
    if not store.in_memory and store.cache_dir.is_dir():
        for pq_f in store.cache_dir.glob(pattern):
            stems.add(pq_f.stem)
            try:
                pq_f.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Failed to remove cached parquet %s: %s", pq_f, exc)
    return stems


def _clear_blocking_cache_rows(store: Any) -> None:
    if not store.in_memory and not store.sqlite_path.is_file():
        return
    try:
        with store.uow() as u:
            u.execute(delete(BlockingCache))
    except OperationalError as exc:
        if not _is_missing_sqlite_table(exc):
            raise
        logger.debug("Skipping BlockingCache clear on uninitialized store: %s", exc)


def invalidate_normalization_artifacts(store: Any, *, reason: str | None = None) -> dict[str, dict[str, Any]]:
    store._ensure_open()
    norm_names = {
        f"norm_{s['name']}" for s in (store.read_config().get("sources") or []) if isinstance(s, dict) and s.get("name")
    }
    norm_names.update(_unlink_cache_glob(store, "norm_*.parquet"))
    if store._duckdb_con is not None:
        with closing(store.get_duckdb_cursor()) as cur:
            rows = cur.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' AND starts_with(table_name, 'norm_')"
            ).fetchall()
            norm_names.update(str(r[0]) for r in rows)
            for nt in norm_names:
                drop_rel(cur, nt)
            invalidate_tf_cache(cur, None if store.in_memory else store.cache_dir)
    else:
        _unlink_cache_glob(store, "tf_*.parquet")
    with store._lock:
        store._hydrated_views.difference_update(norm_names)
    if norm_names:
        store.clear_table_counts(*sorted(norm_names))
    _clear_blocking_cache_rows(store)
    return dict(store.invalidate_downstream_stages("ingest", reason=reason or DEFAULT_STALE_REASONS["normalize"]))


def read_config(store: Any) -> dict[str, Any]:
    @retriable_uow()
    def _load() -> dict[str, Any]:
        with store.get_sqlite_session() as s:
            return dict(m.draft_config_json) if (m := s.get(Meta, 1)) and isinstance(m.draft_config_json, dict) else {}

    with store._lock:
        store._ensure_open()
        if store._config_cache is not None:
            return copy.deepcopy(store._config_cache)
        loaded = _load()
        store._config_cache = copy.deepcopy(loaded)
        return loaded


def write_config(store: Any, config: dict[str, Any]) -> None:
    payload = copy.deepcopy(config)
    if not store.in_memory and isinstance(srcs := payload.get("sources"), list):
        payload["sources"] = _normalize_source_entries(srcs, store.project_dir)

    @retriable_uow()
    def _save() -> None:
        with store.uow() as s:
            if meta := s.get(Meta, 1):
                meta.draft_config_json = payload
                meta.updated_at = _utc_now()
                s.add(meta)
            else:
                s.add(_new_meta(payload))

    with store._sqlite_lock, store._lock:
        store._ensure_open()
        prev_ah = (
            str((store._config_cache or {}).get("active_blocking_hash") or "").strip()
            if store._config_cache is not None
            else None
        )
        store._config_cache = None
        _save()
        store._config_cache = copy.deepcopy(payload)
        new_ah = str(payload.get("active_blocking_hash") or "").strip()
        sync_pairs = (
            not store.in_memory
            and store._duckdb_con is not None
            and (prev_ah is None or prev_ah != new_ah)
            and bool(new_ah or prev_ah)
        )
    if sync_pairs:
        sync_scored_views_for_blocking_hash(store)
