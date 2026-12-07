"""Bundled benchmark preset dataset preparation and ingestion helpers."""

from __future__ import annotations

import contextlib
import logging
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status

from fused_engine.api.deps import get_optional_store, prob
from fused_engine.api.routers.projects_crud import (
    _PROJECT_LIFECYCLE_LOCK,
    _activate_project_store,
    _check_no_active_jobs,
    _preset_base_dir,
    _resolve_project_path,
    _switch_store,
)
from fused_engine.schemas import MacroDefinition
from fused_engine.sqlutil import escape_identifier, sql_str
from fused_engine.storage.store import ProjectStore, StageName, is_path_locked_in_process

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fused_engine.ingest import IngestPipeline

logger = logging.getLogger(__name__)

_DATASET_FILES: dict[str, list[tuple[str, str]]] = {
    "fake_1000": [("fake_1000", "fake_1000.parquet")],
    "historical_50k": [("historical_50k", "historical_50k.parquet")],
    "febrl3": [("febrl3", "febrl3.parquet")],
    "febrl4": [("febrl4a", "febrl4a.parquet"), ("febrl4b", "febrl4b.parquet")],
    "transactions_origin_destination": [
        ("transactions_origin", "transactions_origin.parquet"),
        ("transactions_destination", "transactions_destination.parquet"),
    ],
}
_CANONICAL_DATASET_IDS: dict[str, str] = {
    "fake_1000": "fake_1000",
    "historical_50k": "historical_50k",
    "febrl3": "febrl3",
    "febrl3_link_and_dedupe": "febrl3_link_and_dedupe",
    "febrl4": "febrl4",
    "febrl4a_4b": "febrl4",
    "transactions_origin_destination": "transactions_origin_destination",
}


def _open_and_activate_preset(target_dir: Path, canonical_id: str) -> ProjectStore:
    return _activate_project_store(target_dir, project_name=canonical_id, force=True)


def _resolve_custom_preset_dir(path: str) -> Path:
    if "\0" in path:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_PROJECT_PATH",
            "Custom project path contains invalid characters.",
            "Provide a valid filesystem path without null bytes.",
        )
    stripped = path.strip()
    if not stripped:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_PROJECT_PATH",
            "Custom project path cannot be whitespace.",
            "Provide a valid directory path or omit 'path'.",
        )
    try:
        preset_dir = _resolve_project_path(stripped)
        is_file = preset_dir.exists() and preset_dir.is_file()
        is_non_empty = preset_dir.exists() and not is_file and any(preset_dir.iterdir())
    except HTTPException:
        raise
    except (ValueError, OSError) as exc:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_PROJECT_PATH",
            f"Invalid project path: {path}",
            "Provide a valid, accessible filesystem path.",
        ) from exc
    if is_file:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_PROJECT_PATH",
            f"Project path exists and is a file: {path}",
            "Provide a directory path, not an existing file.",
        )
    if is_non_empty:
        raise prob(
            status.HTTP_409_CONFLICT,
            "PROJECT_DIR_NOT_EMPTY",
            f"Target directory already exists and is not empty: {path}",
            "Provide an empty directory path or omit 'path' to use an app-managed preset directory.",
        )
    return preset_dir


def _cleanup_orphan_preset_dirs(base_presets: Path, canonical_id: str) -> None:
    if not base_presets.is_dir():
        return
    orphan_re = re.compile(rf"^preset_{re.escape(canonical_id)}_[0-9a-f]{{6}}$")
    for orphan in base_presets.iterdir():
        if orphan_re.match(orphan.name) and orphan.is_dir() and not is_path_locked_in_process(orphan / ".fuse.lock"):
            shutil.rmtree(orphan, ignore_errors=True)


def _ensure_preset_store(canonical_id: str, path: str | None = None) -> ProjectStore:
    with _PROJECT_LIFECYCLE_LOCK:
        if path is not None:
            custom_dir = _resolve_custom_preset_dir(path)
            _check_no_active_jobs(force=True)
            return _open_and_activate_preset(custom_dir, canonical_id)
        _check_no_active_jobs(force=True)
        base_presets = _preset_base_dir()
        default_dir = base_presets / f"preset_{canonical_id}"
        prev = get_optional_store()
        if prev is not None and not prev.in_memory and prev.project_dir.resolve() == default_dir.resolve():
            _switch_store(None, force=True)
        _cleanup_orphan_preset_dirs(base_presets, canonical_id)
        if default_dir.exists():
            shutil.rmtree(default_dir, ignore_errors=True)
        target = (
            default_dir if not default_dir.exists() else base_presets / f"preset_{canonical_id}_{uuid.uuid4().hex[:6]}"
        )
        return _open_and_activate_preset(target, canonical_id)


def _materialize_preset_norm_tables(
    store: ProjectStore, loaded_sources: list[str], preset_cfg: Mapping[str, object]
) -> bool:
    from fused_engine.libraries import SynonymStore
    from fused_engine.normalize import materialize_source_norm

    if not loaded_sources or not isinstance(raw_macros := preset_cfg.get("macros"), list):
        return False
    ok = True
    with contextlib.closing(store.get_duckdb_cursor()) as cur:
        syn_store = SynonymStore(store)
        macros_objs = [MacroDefinition.model_validate(m) for m in raw_macros]
        for src_name in loaded_sources:
            try:
                materialize_source_norm(store, cur, src_name, macros_objs, syn_store)
            except Exception:
                ok = False
                logger.debug("Failed to materialize normalized table for %s", src_name, exc_info=True)
    return ok


def _ingest_febrl3_split(store: ProjectStore, pipeline: IngestPipeline, datasets_dir: Path) -> tuple[list[str], int]:
    base_pq = datasets_dir / "febrl3.parquet"
    if not base_pq.is_file():
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "DATASET_FILE_NOT_FOUND",
            f"Bundled dataset file 'febrl3.parquet' not found at {datasets_dir}",
            "Ensure the FUSE resources directory is installed or set FUSE_RESOURCES_DIR.",
        )
    temp_dir = Path(tempfile.gettempdir()) if store.in_memory else store.temp_dir
    temp_dir.mkdir(parents=True, exist_ok=True)
    split_id = uuid.uuid4().hex
    pq_a, pq_b = temp_dir / f"febrl3_a_{split_id}.parquet", temp_dir / f"febrl3_b_{split_id}.parquet"
    loaded_sources, total_rows = list[str](), 0
    try:
        with contextlib.closing(store.get_duckdb_cursor()) as split_cur:
            base_pq_sql = sql_str(base_pq.as_posix())
            cols_sql = ", ".join(
                escape_identifier(str(r[0]))
                for r in split_cur.execute(f"DESCRIBE SELECT * FROM read_parquet({base_pq_sql})").fetchall()  # noqa: S608
            )
            for mod_val, out_pq in ((1, pq_a), (0, pq_b)):
                split_cur.execute(
                    f"COPY (SELECT {cols_sql} FROM (SELECT {cols_sql}, ROW_NUMBER() OVER (ORDER BY unique_id) AS _rn FROM read_parquet({base_pq_sql})) WHERE _rn % 2 = {mod_val}) TO {sql_str(out_pq.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)"  # noqa: S608
                )
        for src_name, split_pq in (("febrl3_a", pq_a), ("febrl3_b", pq_b)):
            res = pipeline.ingest_source(source_name=src_name, file_path=split_pq, unique_id_col="unique_id")
            loaded_sources.append(res.source_name)
            total_rows += res.row_count
    finally:
        for tmp_pq in (pq_a, pq_b):
            with contextlib.suppress(OSError):
                tmp_pq.unlink(missing_ok=True)
    return loaded_sources, total_rows


def _ingest_standard_dataset(canonical_id: str, pipeline: IngestPipeline, datasets_dir: Path) -> tuple[list[str], int]:
    loaded_sources, total_rows = list[str](), 0
    for src_name, filename in _DATASET_FILES.get(canonical_id, [(canonical_id, f"{canonical_id}.parquet")]):
        pq_path = datasets_dir / filename
        if not pq_path.is_file():
            raise prob(
                status.HTTP_404_NOT_FOUND,
                "DATASET_FILE_NOT_FOUND",
                f"Bundled dataset file '{filename}' not found at {datasets_dir}",
                "Ensure the FUSE resources directory is installed or set FUSE_RESOURCES_DIR.",
            )
        res = pipeline.ingest_source(source_name=src_name, file_path=pq_path, unique_id_col="unique_id")
        loaded_sources.append(res.source_name)
        total_rows += res.row_count
    return loaded_sources, total_rows


def _format_project_rel_path(project_dir: Path, target: Path) -> str:
    resolved = target.resolve()
    try:
        return resolved.relative_to(project_dir.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _apply_preset_config(
    store: ProjectStore, canonical_id: str, loaded_sources: list[str], preset_cfg: Mapping[str, object] | None
) -> None:
    from fused_engine.ingest import get_effective_sources_dir

    eff_sources_dir = get_effective_sources_dir(store) if canonical_id == "febrl3_link_and_dedupe" else None

    def _mutate(cfg: dict[str, Any]) -> None:
        for src in cfg.get("sources") or []:
            if isinstance(src, dict) and src.get("name") in loaded_sources:
                src["truth_col"] = "cluster"
                if eff_sources_dir is not None:
                    src["file_path"] = _format_project_rel_path(
                        store.project_dir, eff_sources_dir / f"{src['name']}.parquet"
                    )
        if preset_cfg:
            for k in (
                "link_mode",
                "semantic_types",
                "macros",
                "blocking",
                "comparisons",
                "training_rules",
                "deterministic_matching_rules",
                "deterministic_recall",
            ):
                if k in preset_cfg:
                    cfg[k] = preset_cfg[k]

    store.update_config(_mutate)


def _finalize_preset_stages(
    store: ProjectStore, canonical_id: str, loaded_sources: list[str], preset_cfg: Mapping[str, object] | None
) -> list[str]:
    from fused_engine.profile import submit_profile_job

    with contextlib.suppress(Exception):
        store.mark_stage_done("ingest", invalidate_downstream=True, reason=f"Preset '{canonical_id}' loaded")
    if preset_cfg:
        norm_ok = _materialize_preset_norm_tables(store, loaded_sources, preset_cfg)
        stages_to_mark: tuple[StageName, ...] = (
            ("normalize", "blocking", "comparisons") if norm_ok else ("blocking", "comparisons")
        )
        for stage_name in stages_to_mark:
            with contextlib.suppress(Exception):
                store.mark_stage_done(
                    stage_name, invalidate_downstream=False, reason=f"Preset '{canonical_id}' applied"
                )
    profile_job_ids: list[str] = []
    for src_name in loaded_sources:
        with contextlib.suppress(Exception):
            profile_job_ids.append(submit_profile_job(store, src_name))
    return profile_job_ids
