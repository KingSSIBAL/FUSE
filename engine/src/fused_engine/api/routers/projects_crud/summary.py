"""Project summary, artifact discovery, recent project registry, and library lookup helpers."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import tempfile
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from fused_engine.api.deps import count_decided_labels, parse_config_models
from fused_engine.schemas import SynonymEntry
from fused_engine.schemas.ingest_projects import ProjectDetailSummary
from fused_engine.sqlutil import is_valid_parquet, normalize_link_mode, replace_atomic
from fused_engine.storage.models import Meta, ModelVersion
from fused_engine.storage.store import (
    ProjectStore,
    StalenessGraph,
    _read_yaml_dict,
    find_pool_parquets,
    find_scored_parquets,
    hash16,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

_RECENT_LOCK = threading.Lock()


def _fuse_data_dir() -> Path:
    if data_env := os.environ.get("FUSED_DATA_DIR", "").strip():
        return Path(data_env)
    if pt := os.environ.get("PYTEST_CURRENT_TEST", "").strip():
        return Path(tempfile.gettempdir()) / "fuse_test_data" / hash16(f"{os.getpid()}:{pt.split(' (')[0]}")
    return Path(os.environ.get("APPDATA") or Path.home()) / "FUSE"


def _preset_base_dir() -> Path:
    if data_env := os.environ.get("FUSED_DATA_DIR", "").strip():
        return Path(data_env) / "presets"
    if "PYTEST_CURRENT_TEST" in os.environ:
        return Path(tempfile.gettempdir()) / "fuse_presets"
    return Path(os.environ.get("APPDATA") or Path.home()) / "FUSE" / "presets"


def _is_parquet_file(p: Path) -> bool:
    return p.is_file() and is_valid_parquet(p)


def _write_recent_paths(reg_path: Path, paths: list[str]) -> None:
    with contextlib.suppress(OSError):
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = reg_path.with_suffix(f".json.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(json.dumps(paths, indent=2), encoding="utf-8")
            replace_atomic(tmp, reg_path)
        finally:
            tmp.unlink(missing_ok=True)


def _read_recent_paths() -> list[Path]:
    reg = _fuse_data_dir() / "recent_projects.json"
    with _RECENT_LOCK:
        if not reg.is_file():
            return []
        raw_list: list[Any] = []
        with contextlib.suppress(OSError, ValueError):
            if isinstance(parsed := json.loads(reg.read_text(encoding="utf-8")), list):
                raw_list = parsed
        valid, seen, dirty = list[Path](), set[str](), False
        for item in raw_list:
            raw_s = item.get("path") if isinstance(item, dict) else (item if isinstance(item, str) else None)
            if not isinstance(raw_s, str) or not raw_s.strip():
                dirty = True
                continue
            p = Path(raw_s).resolve()
            key = os.path.normcase(str(p))
            if key in seen or not p.is_dir() or not (p / "project.sqlite").is_file():
                dirty = True
                continue
            seen.add(key)
            valid.append(p)
        if dirty:
            _write_recent_paths(reg, [str(p) for p in valid])
        return valid


def _record_recent_project(store: ProjectStore) -> None:
    if store.in_memory:
        return
    reg = _fuse_data_dir() / "recent_projects.json"
    cur_str = str(store.project_dir.resolve())
    cur_key = os.path.normcase(cur_str)
    with _RECENT_LOCK:
        existing: list[str] = []
        if reg.is_file():
            with contextlib.suppress(OSError, ValueError):
                if isinstance(parsed := json.loads(reg.read_text(encoding="utf-8")), list):
                    existing = [
                        s
                        for x in parsed
                        if isinstance(s := (x.get("path") if isinstance(x, dict) else x), str) and s.strip()
                    ]
        merged = [
            cur_str,
            *(
                p
                for p in existing
                if os.path.normcase(str(Path(p).resolve())) != cur_key and (Path(p) / "project.sqlite").is_file()
            ),
        ][:50]
        _write_recent_paths(reg, merged)


def _fmt_iso(val: Any) -> str | None:
    if isinstance(val, datetime):
        return (val.astimezone(UTC) if val.tzinfo else val.replace(tzinfo=UTC)).isoformat()
    return str(val) if isinstance(val, str) and val.strip() else None


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        with contextlib.suppress(ValueError):
            if isinstance(parsed := json.loads(raw), dict):
                return parsed
    return {}


def _sum_source_rows(cfg_sources: list[dict[str, Any]], table_counts: Mapping[str, Any], proj_dir: Path | None) -> int:
    if any(isinstance(s.get("row_count"), int) for s in cfg_sources):
        return sum(
            int(s["row_count"]) for s in cfg_sources if isinstance(s.get("row_count"), int) and int(s["row_count"]) >= 0
        )
    src_names = [str(s["name"]) for s in cfg_sources if s.get("name")]
    if src_names and table_counts:
        vals = [
            int(v)
            for n in src_names
            if isinstance(v := (table_counts.get(n) if n in table_counts else table_counts.get(f"src_{n}")), int)
        ]
        if vals:
            return sum(vals)
    if proj_dir is not None and (sdir := proj_dir / "sources").is_dir():
        import pyarrow.parquet as pq

        total = 0
        for f in sdir.glob("*.parquet"):
            with contextlib.suppress(Exception):
                if _is_parquet_file(f):
                    total += int(pq.read_metadata(f).num_rows)
        return total
    return 0


def _disk_has_predictions(proj_dir: Path, store: ProjectStore | None, active_ver: str | None) -> bool:
    if store is not None:
        if (
            "scored_pairs" in store.hydrated_views
            or find_scored_parquets(store, active_ver, fallback_any=True)
            or find_pool_parquets(store, active_ver, fallback_any=True)
        ):
            return True
        if str((store.read_config() or {}).get("active_blocking_hash") or "").strip():
            return False
    pdir = proj_dir / "pairs"
    return pdir.is_dir() and any(
        _is_parquet_file(f) for f in pdir.rglob("*.parquet") if "scored" in f.parts or "pool" in f.parts
    )


def _disk_has_clusters(proj_dir: Path, store: ProjectStore | None, active_ver: str | None) -> bool:
    if store is not None and "clusters" in store.hydrated_views:
        return True
    cdir = proj_dir / "cache"
    if not cdir.is_dir():
        return False
    if active_ver and _is_parquet_file(cdir / f"clusters_{active_ver}.parquet"):
        return True
    return _is_parquet_file(cdir / "clusters.parquet") or any(
        _is_parquet_file(f) for f in cdir.glob("clusters_v*.parquet")
    )


def _in_memory_artifact_flags(
    has_sources: bool, norm_done: bool, store: ProjectStore | None
) -> tuple[bool, bool, bool, bool, bool]:
    prof_ok, has_pred, has_clust = False, False, False
    if store is not None and store._duckdb_con is not None:
        with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as cur:
            tbls = {
                str(r[0])
                for r in cur.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
                ).fetchall()
            }
            has_sources = has_sources or any(t.startswith("src_") for t in tbls)
            prof_ok = any(t.startswith("profile_") for t in tbls)
            has_pred = "scored_pairs" in tbls or any(t.startswith("scored_v") for t in tbls)
            has_clust = "clusters" in tbls or any(t.startswith("clusters_v") for t in tbls)
    return has_sources, prof_ok, norm_done, has_pred, has_clust


def _compute_artifact_flags(
    proj_dir: Path | None,
    in_memory: bool,
    cfg_sources: list[dict[str, Any]],
    stage_state: Mapping[str, Any],
    active_ver: str | None,
    store: ProjectStore | None,
) -> tuple[bool, bool, bool, bool, bool]:
    src_names = [str(s["name"]) for s in cfg_sources if s.get("name")]
    has_src_pqs = bool(
        proj_dir is not None
        and not in_memory
        and (proj_dir / "sources").is_dir()
        and any(_is_parquet_file(f) for f in (proj_dir / "sources").glob("*.parquet"))
    )
    has_sources = bool(cfg_sources or has_src_pqs)
    norm_done = isinstance(ns := stage_state.get("normalize"), dict) and ns.get("status") == "done"
    if proj_dir is None or in_memory:
        return _in_memory_artifact_flags(has_sources, norm_done, store)
    cdir = proj_dir / "cache"
    prof_ok = (bool(src_names) and all(_is_parquet_file(cdir / f"profile_{n}.parquet") for n in src_names)) or (
        not src_names and cdir.is_dir() and any(_is_parquet_file(f) for f in cdir.glob("profile_*.parquet"))
    )
    if not prof_ok and store is not None and store._duckdb_con is not None:
        with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as cur:
            prof_ok = bool(
                cur.execute(
                    "SELECT 1 FROM information_schema.tables WHERE table_schema = 'main' AND starts_with(table_name, 'profile_') LIMIT 1"
                ).fetchone()
            )
    norm_files_ok = (not has_src_pqs) or (
        bool(src_names) and all(_is_parquet_file(cdir / f"norm_{n}.parquet") for n in src_names)
    )
    return (
        has_sources,
        prof_ok,
        bool(norm_done and norm_files_ok),
        _disk_has_predictions(proj_dir, store, active_ver),
        _disk_has_clusters(proj_dir, store, active_ver),
    )


def _build_project_summary(
    path_str: str,
    name: str,
    cfg: Mapping[str, Any],
    created_at: str | None,
    updated_at: str | None,
    row_cnt: int,
    labels_cnt: int,
    flags: tuple[bool, bool, bool, bool, bool],
    has_model: bool,
    active_ver: str | None,
    is_applied: bool,
) -> ProjectDetailSummary:
    has_src, is_prof, is_norm, has_pred, has_clust = flags
    return ProjectDetailSummary(
        id=path_str,
        name=name,
        path=path_str,
        created_at=created_at,
        updated_at=updated_at,
        link_mode=normalize_link_mode(cfg.get("link_mode"), "dedupe_only"),
        row_count=row_cnt,
        label_count=labels_cnt,
        has_sources=has_src,
        is_profiled=is_prof,
        is_normalized=is_norm,
        has_model=has_model,
        active_model_version=active_ver,
        is_model_applied=is_applied,
        has_predictions=has_pred,
        has_clusters=has_clust,
    )


def _project_summary(
    store: ProjectStore, name: str | None = None, default_name: str = "Active Project"
) -> ProjectDetailSummary:
    cfg = store.read_config()
    p = str(store.project_dir)
    proj_name = name or str(cfg.get("name") or default_name)
    cfg_sources = [s for s in (cfg.get("sources") or []) if isinstance(s, dict)]
    stage_state = store.get_stage_state()
    labels_cnt, has_model, active_ver, is_applied, created_at, updated_at = 0, False, None, False, None, None
    with contextlib.suppress(Exception), store.get_sqlite_session() as s:
        labels_cnt = count_decided_labels(s)
        mvs = list(
            s.scalars(select(ModelVersion).order_by(ModelVersion.applied.desc(), ModelVersion.created_at.desc()))
        )
        has_model = bool(mvs)
        applied_mv = next((m for m in mvs if m.applied), None)
        chosen_mv = applied_mv or (mvs[0] if mvs else None)
        active_ver = chosen_mv.version if chosen_mv else None
        is_applied = applied_mv is not None
        if (meta := s.get(Meta, 1)) is not None:
            created_at, updated_at = _fmt_iso(meta.created_at), _fmt_iso(meta.updated_at)
    proj_dir = None if store.in_memory else store.project_dir
    row_cnt = _sum_source_rows(cfg_sources, store.get_table_counts(), proj_dir)
    flags = _compute_artifact_flags(proj_dir, store.in_memory, cfg_sources, stage_state, active_ver, store)
    return _build_project_summary(
        p, proj_name, cfg, created_at, updated_at, row_cnt, labels_cnt, flags, has_model, active_ver, is_applied
    )


def _closed_project_summary(proj_dir: Path) -> ProjectDetailSummary | None:
    sqlite_path = proj_dir / "project.sqlite"
    if not sqlite_path.is_file():
        return None
    draft_cfg, stage_raw, counts_raw = dict[str, Any](), dict[str, Any](), dict[str, Any]()
    labels_cnt, has_model, active_ver, is_applied, created_at, updated_at = 0, False, None, False, None, None
    with (
        contextlib.suppress(Exception),
        contextlib.closing(sqlite3.connect(f"{sqlite_path.resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)) as con,
    ):
        if mrow := con.execute(
            "SELECT draft_config_json, stage_state_json, table_counts_json, created_at, updated_at FROM meta WHERE id = 1"
        ).fetchone():
            draft_cfg, stage_raw, counts_raw = (
                _parse_json_dict(mrow[0]),
                _parse_json_dict(mrow[1]),
                _parse_json_dict(mrow[2]),
            )
            created_at, updated_at = _fmt_iso(mrow[3]), _fmt_iso(mrow[4])
        with contextlib.suppress(sqlite3.Error):
            lrow = con.execute("SELECT COUNT(*) FROM labels_current WHERE clerical_match_score IS NOT NULL").fetchone()
            labels_cnt = int(lrow[0]) if lrow and lrow[0] is not None else 0
        with contextlib.suppress(sqlite3.Error):
            mv_rows = con.execute(
                "SELECT version, applied FROM model_versions ORDER BY applied DESC, created_at DESC"
            ).fetchall()
            has_model = bool(mv_rows)
            applied_row = next((r for r in mv_rows if bool(r[1])), None)
            chosen_row = applied_row or (mv_rows[0] if mv_rows else None)
            active_ver = str(chosen_row[0]) if chosen_row and chosen_row[0] else None
            is_applied = applied_row is not None
    if updated_at is None:
        with contextlib.suppress(OSError):
            updated_at = datetime.fromtimestamp(sqlite_path.stat().st_mtime, tz=UTC).isoformat()
    cfg = draft_cfg if draft_cfg else (_read_yaml_dict(proj_dir / "project.yaml") or {})
    cfg_sources = [s for s in (cfg.get("sources") or []) if isinstance(s, dict)]
    stage_state = StalenessGraph.ensure_initialized(stage_raw)
    row_cnt = _sum_source_rows(cfg_sources, counts_raw, proj_dir)
    flags = _compute_artifact_flags(proj_dir, False, cfg_sources, stage_state, active_ver, None)
    p = str(proj_dir.resolve())
    return _build_project_summary(
        p,
        str(cfg.get("name") or proj_dir.name),
        cfg,
        created_at,
        updated_at,
        row_cnt,
        labels_cnt,
        flags,
        has_model,
        active_ver,
        is_applied,
    )


def _safe_stat_size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


def _duckdb_artifact_bytes(store: ProjectStore) -> int:
    total = 0
    for d in (store.cache_dir, store.pairs_dir):
        if d.is_dir():
            total += sum(_safe_stat_size(f) for f in d.rglob("*.parquet") if _is_parquet_file(f))
    return total


def _load_project_library_entries(store: ProjectStore, cfg: Mapping[str, Any]) -> list[SynonymEntry]:
    from fused_engine.libraries import SynonymStore

    with contextlib.suppress(Exception):
        rows, _ = SynonymStore(store).list_synonyms(scope="project", unconstrained_export=True)
        if rows:
            return [
                SynonymEntry(
                    id=r.id,
                    category=r.category,
                    term=r.term,
                    canonical=r.canonical,
                    variants=r.variants_json or [],
                    scope="project",
                    created_at=_fmt_iso(getattr(r, "created_at", None)),
                    updated_at=_fmt_iso(getattr(r, "updated_at", None)),
                )
                for r in rows
            ]
    return parse_config_models(cfg, "libraries", SynonymEntry)
