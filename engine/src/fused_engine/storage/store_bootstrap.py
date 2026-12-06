"""ProjectStore bootstrap helpers: RO config probes, governor seeding, and Meta initialization."""

from __future__ import annotations

import copy
import json
import logging
import sqlite3
from contextlib import closing, suppress
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import yaml
from sqlalchemy.exc import OperationalError

from fused_engine import __version__
from fused_engine.governor import MemoryGovernor
from fused_engine.storage.database import CURRENT_SCHEMA_VERSION
from fused_engine.storage.models import AuditLog, Meta
from fused_engine.storage.staleness import default_stage_state

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)


def _is_missing_sqlite_table(exc: BaseException) -> bool:
    return isinstance(exc, OperationalError) and "no such table" in str(exc).lower()


def _new_meta(cfg: dict[str, Any]) -> Meta:
    return Meta(
        id=1,
        schema_version=CURRENT_SCHEMA_VERSION,
        fused_version=__version__,
        draft_config_json=cfg,
        stage_state_json=default_stage_state(),
        table_counts_json={},
    )


def _read_yaml_dict(yaml_path: Path) -> dict[str, Any] | None:
    if not yaml_path.exists():
        return None
    with suppress(OSError, yaml.YAMLError), yaml_path.open(encoding="utf-8") as f:
        if isinstance(loaded := yaml.safe_load(f), dict):
            return loaded
    return None


def _read_sqlite_config_ro(sqlite_path: Path) -> dict[str, Any] | None:
    if not sqlite_path.is_file():
        return None
    try:
        with closing(sqlite3.connect(f"{sqlite_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)) as con:
            if row := con.execute("SELECT draft_config_json FROM meta WHERE id = 1").fetchone():
                raw = row[0]
                parsed = (
                    raw
                    if isinstance(raw, dict)
                    else (json.loads(raw) if isinstance(raw, str) and raw.strip() else None)
                )
                if isinstance(parsed, dict) and parsed:
                    return parsed
    except (sqlite3.Error, OSError, ValueError) as exc:
        logger.debug("Read-only SQLite config probe skipped for %s: %s", sqlite_path, exc)
    return None


def _load_initial_governor(sqlite_path: Path, yaml_path: Path, *, in_memory: bool) -> MemoryGovernor:
    mem_lim: int | None = None
    threads: int | None = None
    if not in_memory:
        cfg = _read_sqlite_config_ro(sqlite_path) or _read_yaml_dict(yaml_path) or {}
        try:
            if cfg.get("governor_memory_limit_mb") is not None:
                mem_lim = int(cfg["governor_memory_limit_mb"]) * 1024**2
            threads = cfg.get("governor_threads")
        except (ValueError, TypeError) as exc:
            logger.warning("Ignoring invalid governor overrides in project config: %s", exc)
    return MemoryGovernor(override_mem_limit=mem_lim, override_threads=threads)


def _ensure_calibration(store: Any, cfg: dict[str, Any]) -> bool:
    if "calibration" in cfg:
        return False
    try:
        cfg["calibration"] = asdict(store.governor.calibrate_hardware())
        return True
    except Exception as exc:
        logger.warning("Hardware calibration skipped during project open: %s", exc)
        return False


def _load_existing_meta(store: Any, meta: Meta) -> tuple[dict[str, Any], bool]:
    cfg = dict(meta.draft_config_json or {})
    cfg_dirty = False
    if not cfg and not store.in_memory and (disk := _read_yaml_dict(store.yaml_path)):
        cfg = dict(disk)
        cfg_dirty = True
    if _ensure_calibration(store, cfg):
        cfg_dirty = True
    if cfg_dirty:
        meta.draft_config_json = cfg
    stage_dirty = not meta.stage_state_json
    if stage_dirty:
        meta.stage_state_json = default_stage_state()
    return cfg, cfg_dirty or stage_dirty


def _seed_or_load_meta(store: Any, project_name: str) -> dict[str, Any]:
    def_cfg: dict[str, Any] = {
        "name": project_name,
        "description": "",
        "link_mode": "dedupe",
        "sources": [],
        "macros": [],
        "blocking": [],
        "comparisons": [],
    }
    counts: dict[str, int] = {}
    with store.get_sqlite_session() as s:
        if not (meta := s.get(Meta, 1)):
            cfg = dict((None if store.in_memory else _read_yaml_dict(store.yaml_path)) or def_cfg)
            _ensure_calibration(store, cfg)
            s.add(_new_meta(cfg))
            s.add(AuditLog(actor="system", action="project_created", target=project_name))
        else:
            cfg, dirty = _load_existing_meta(store, meta)
            if isinstance(meta.table_counts_json, dict):
                counts = {k: int(v) for k, v in meta.table_counts_json.items()}
            if dirty:
                s.add(meta)
    with store._lock:
        store._config_cache = copy.deepcopy(cfg)
        store._table_counts_cache = counts
        store._table_counts_loaded = True
    return cfg
