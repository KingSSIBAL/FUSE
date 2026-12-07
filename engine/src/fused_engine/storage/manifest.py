"""Project format manifest (manifest.json), Parquet pool metadata migration, and JSON blob upcasters."""

from __future__ import annotations

import json
import uuid
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq
from sqlalchemy import text

from fused_engine import __version__
from fused_engine.errors import FuseProblemError
from fused_engine.sqlutil import canonical_link_type, normalize_link_mode, replace_atomic
from fused_engine.storage.staleness import StalenessGraph

if TYPE_CHECKING:
    from sqlalchemy import Connection

CURRENT_FORMAT_VERSION = "1.0.0"
CURRENT_BLOB_SCHEMA_VERSION = "1.0.0"
MANIFEST_FILENAME = "manifest.json"
POOL_META_KEY = b"fuse_pool_meta"
_SOURCE_PATH_KEYS = ("path", "parquet_path", "file_path")
_PROJECT_SUBDIRS = ("sources", "cache", "pairs", "models", "review", "exports", "libraries")
_CONFIG_NONE_DEFAULTS: dict[str, Any] = {
    "name": "Untitled Project",
    "description": "",
    "link_mode": "dedupe",
    "sources": [],
    "macros": [],
    "blocking": [],
    "comparisons": [],
    "deterministic_matching_rules": [],
    "libraries": [],
    "semantic_types": {},
    "default_reviewer": "reviewer",
    "seed": 42,
}


def parse_semver(version: str) -> tuple[int, ...]:
    """Parse a dot-separated numeric semver string into an integer tuple."""
    parts = [p.strip() for p in version.strip().split(".")]
    if not parts or any(not p or not (p.isascii() and p.isdigit()) for p in parts):
        raise FuseProblemError(
            409,
            f"Invalid project format_version '{version}' in {MANIFEST_FILENAME}.",
            title="Invalid Project Manifest",
            code="PROJECT_MANIFEST_INVALID",
            remediation=f"Restore a valid {MANIFEST_FILENAME} with a numeric semver format_version.",
        )
    return tuple(int(p) for p in parts)


def _read_manifest(manifest_path: Path) -> dict[str, str]:
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FuseProblemError(
            409,
            f"Failed to read {MANIFEST_FILENAME}: {exc}",
            title="Invalid Project Manifest",
            code="PROJECT_MANIFEST_INVALID",
            remediation=f"Inspect or restore {MANIFEST_FILENAME} from a backup.",
        ) from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("format_version"), str):
        raise FuseProblemError(
            409,
            f"{MANIFEST_FILENAME} must be a JSON object containing a string 'format_version'.",
            title="Invalid Project Manifest",
            code="PROJECT_MANIFEST_INVALID",
            remediation=f"Restore a valid {MANIFEST_FILENAME} from a backup.",
        )
    return {str(k): str(v) for k, v in raw.items()}


def _write_manifest_atomic(manifest_path: Path, payload: dict[str, str]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_name(f"{manifest_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        replace_atomic(tmp, manifest_path)
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


def validate_existing_manifest(
    project_dir: Path, *, format_version: str = CURRENT_FORMAT_VERSION
) -> dict[str, str] | None:
    """Validate manifest.json if present (failing closed if invalid or format_version > current); return None if absent."""
    manifest_path = project_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        return None
    data = _read_manifest(manifest_path)
    file_ver = data["format_version"]
    if parse_semver(file_ver) > parse_semver(format_version):
        raise FuseProblemError(
            409,
            f"Project format_version {file_ver} is newer than supported version {format_version}.",
            title="Unsupported Project Format",
            code="PROJECT_FORMAT_NEWER_THAN_APP",
            remediation=f"Upgrade FUSE to open projects created with format_version {file_ver}.",
        )
    return data


def validate_or_create_manifest(
    project_dir: Path,
    *,
    schema_version: str,
    app_version: str = __version__,
    format_version: str = CURRENT_FORMAT_VERSION,
) -> dict[str, str]:
    """Validate existing manifest.json (failing closed if format_version > current), upgrading older manifests or creating one."""
    existing = validate_existing_manifest(project_dir, format_version=format_version)
    if (
        existing is not None
        and existing.get("format_version") == format_version
        and existing.get("schema_version") == schema_version
    ):
        return existing
    payload = {"format_version": format_version, "app_version": app_version, "schema_version": schema_version}
    _write_manifest_atomic(project_dir / MANIFEST_FILENAME, payload)
    return payload


def _parse_sidecar_pool_meta(raw: str) -> str | None:
    lt_raw, sep, seed_raw = raw.strip().partition("|")
    if not lt_raw.strip():
        return None
    seed = 42
    if sep:
        try:
            seed = int(seed_raw.strip())
        except ValueError:
            return None
    return f"{normalize_link_mode(lt_raw)}|{seed}"


def _embed_pool_meta_in_parquet(pq_path: Path, payload: str) -> None:
    tbl = pq.read_table(pq_path)
    meta = dict(tbl.schema.metadata or {})
    if meta.get(POOL_META_KEY) == payload.encode("utf-8"):
        return
    meta[POOL_META_KEY] = payload.encode("utf-8")
    tmp = pq_path.with_name(f".{pq_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        pq.write_table(tbl.replace_schema_metadata(meta), tmp, compression="zstd", row_group_size=122_880)
        replace_atomic(tmp, pq_path)
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


def migrate_legacy_pool_sidecars(pairs_dir: Path) -> int:
    """Migrate legacy review_pool_*.link_type sidecars into Parquet schema metadata and remove the sidecar files."""
    if not pairs_dir.is_dir():
        return 0
    migrated = 0
    for sidecar in sorted(pairs_dir.glob("**/pool/*.link_type")):
        if not sidecar.is_file():
            continue
        pq_path = sidecar.with_suffix(".parquet")
        with suppress(OSError):
            payload = _parse_sidecar_pool_meta(sidecar.read_text(encoding="utf-8"))
            if payload and pq_path.is_file():
                _embed_pool_meta_in_parquet(pq_path, payload)
                migrated += 1
            sidecar.unlink(missing_ok=True)
    return migrated


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        with suppress(json.JSONDecodeError):
            if isinstance(parsed := json.loads(raw), dict):
                return parsed
    return {}


def _check_blob_schema_version(ver_raw: Any, blob_name: str, *, allow_1_1: bool = False) -> str:
    ver_str = "" if ver_raw is None else str(ver_raw).strip()
    if ver_str in {"", "1.0", "1.0.0"} or (allow_1_1 and ver_str in {"1.1", "1.1.0"}):
        return ver_str
    parts = [p.strip() for p in ver_str.split(".")]
    if len(parts) in (2, 3) and all(p and p.isascii() and p.isdigit() for p in parts):
        nums = tuple(int(p) for p in parts)
        if nums[0] == 0 and nums[1] in (3, 4, 5):
            return ver_str
    raise FuseProblemError(
        409,
        f"Unsupported {blob_name} schema_version '{ver_str}' (expected <= {CURRENT_BLOB_SCHEMA_VERSION}).",
        title="Unsupported Project Schema",
        code="PROJECT_SCHEMA_NEWER_THAN_APP",
        remediation="Upgrade FUSE to open this project.",
    )


def _extract_rel_from_moved_abs(raw_posix: str, project_dir: Path) -> str | None:
    for sub in _PROJECT_SUBDIRS:
        marker = f"/{sub}/"
        if marker in raw_posix:
            rel = f"{sub}/{raw_posix.rsplit(marker, 1)[1]}".strip("/")
            if (project_dir / rel).exists():
                return rel
    return None


def normalize_project_rel_posix(raw: str, project_dir: Path | None) -> str:
    """Normalize project-internal paths to portable relative POSIX strings while preserving external/virtual paths."""
    cleaned = raw.strip()
    if not cleaned or cleaned == ":memory:":
        return raw
    if "/" not in cleaned and "\\" not in cleaned and not Path(cleaned).suffix:
        return raw
    posix = cleaned.replace("\\", "/")
    cand = Path(cleaned)
    is_win_abs = len(posix) >= 3 and posix[0].isalpha() and posix[1] == ":" and posix[2] == "/"
    if not cand.is_absolute() and not is_win_abs:
        return posix[2:] if posix.startswith("./") else posix
    if project_dir is not None:
        if cand.is_absolute():
            with suppress(ValueError, OSError):
                return cand.resolve().relative_to(project_dir.resolve()).as_posix()
        if rel := _extract_rel_from_moved_abs(posix, project_dir):
            return rel
    return cleaned


def _normalize_source_entries(srcs: list[Any], project_dir: Path | None) -> list[Any]:
    norm_srcs: list[Any] = []
    for entry in srcs:
        if not isinstance(entry, dict):
            norm_srcs.append(entry)
            continue
        item = dict(entry)
        for key in _SOURCE_PATH_KEYS:
            if isinstance(val := item.get(key), str):
                item[key] = normalize_project_rel_posix(val, project_dir)
        norm_srcs.append(item)
    return norm_srcs


def _copy_default_value(val: Any) -> Any:
    if isinstance(val, list):
        return list(val)
    return dict(val) if isinstance(val, dict) else val


def _upcast_draft_config(raw: Any, project_dir: Path | None) -> dict[str, Any]:
    cfg = _parse_json_dict(raw)
    if not cfg:
        return {}
    _check_blob_schema_version(cfg.get("schema_version"), "draft_config_json")
    for k, default_val in _CONFIG_NONE_DEFAULTS.items():
        if k in cfg and cfg[k] is None:
            cfg[k] = _copy_default_value(default_val)
    if isinstance(srcs := cfg.get("sources"), list):
        cfg["sources"] = _normalize_source_entries(srcs, project_dir)
    cfg["schema_version"] = CURRENT_BLOB_SCHEMA_VERSION
    return cfg


def upcast_table_counts(raw: Any) -> dict[str, int]:
    """Deterministically upcast Meta.table_counts_json into a clean table_name -> int map."""
    counts: dict[str, int] = {}
    for k, v in _parse_json_dict(raw).items():
        if isinstance(v, bool) or v is None:
            continue
        with suppress(ValueError, TypeError):
            counts[str(k)] = int(v)
    return counts


def upcast_meta_payloads(
    draft_config: Any, stage_state: Any, table_counts: Any, *, project_dir: Path | None = None
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, int]]:
    """Explicit versioned upcaster for all Meta JSON blobs (draft_config_json, stage_state_json, table_counts_json)."""
    return (
        _upcast_draft_config(draft_config, project_dir),
        StalenessGraph.ensure_initialized(_parse_json_dict(stage_state)),
        upcast_table_counts(table_counts),
    )


def upcast_model_version_payloads(
    settings: Any, metrics: Any, lineage: Any
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Explicit versioned upcaster for all ModelVersion JSON blobs (settings_json, metrics_json, lineage_json)."""
    sdict = _parse_json_dict(settings)
    if sdict:
        raw_sv = str(sdict.get("__fuse_splink_version") or "5.0.0").strip()
        if parse_semver(raw_sv)[0] > 5:
            raise FuseProblemError(
                409,
                f"Unsupported model Splink version '{raw_sv}'.",
                title="Unsupported Model Version",
                code="PROJECT_SCHEMA_NEWER_THAN_APP",
                remediation="Upgrade FUSE to open this project.",
            )
        sdict["__fuse_splink_version"] = raw_sv
        if isinstance(lt := sdict.get("link_type"), str) and lt.strip():
            sdict["link_type"] = canonical_link_type(lt)
    mdict = _parse_json_dict(metrics)
    _check_blob_schema_version(mdict.get("schema_version"), "metrics_json")
    mdict["schema_version"] = CURRENT_BLOB_SCHEMA_VERSION
    ldict = _parse_json_dict(lineage)
    lver = _check_blob_schema_version(ldict.get("schema_version"), "lineage_json", allow_1_1=True)
    ldict["schema_version"] = lver if lver in {"1.1", "1.1.0"} else CURRENT_BLOB_SCHEMA_VERSION
    return sdict, mdict, ldict


def _has_table(conn: Connection, table_name: str) -> bool:
    return (
        conn.execute(
            text("SELECT 1 FROM sqlite_master WHERE type='table' AND name=:name"), {"name": table_name}
        ).fetchone()
        is not None
    )


def _upcast_job_checkpoints(conn: Connection, project_dir: Path | None) -> None:
    if not _has_table(conn, "job_checkpoints"):
        return
    for cp_id, out_path in conn.execute(text("SELECT id, output_path FROM job_checkpoints")).fetchall():
        norm = normalize_project_rel_posix(str(out_path or ""), project_dir)
        if norm != out_path:
            conn.execute(text("UPDATE job_checkpoints SET output_path = :p WHERE id = :id"), {"p": norm, "id": cp_id})


def _upcast_model_versions(conn: Connection) -> None:
    if not _has_table(conn, "model_versions"):
        return
    mv_rows = conn.execute(
        text("SELECT version, settings_json, metrics_json, lineage_json FROM model_versions")
    ).fetchall()
    for ver, raw_s, raw_m, raw_l in mv_rows:
        sdict, mdict, ldict = upcast_model_version_payloads(raw_s, raw_m, raw_l)
        conn.execute(
            text(
                "UPDATE model_versions SET settings_json = :s, metrics_json = :m, lineage_json = :l "
                "WHERE version = :ver"
            ),
            {"s": json.dumps(sdict), "m": json.dumps(mdict), "l": json.dumps(ldict), "ver": ver},
        )


def upcast_database_json_blobs(conn: Connection, *, project_dir: Path | None = None) -> None:
    """Upcast Meta & ModelVersion JSON blobs and relativize JobCheckpoint output paths in-place."""
    if _has_table(conn, "meta"):
        row = conn.execute(
            text("SELECT draft_config_json, stage_state_json, table_counts_json FROM meta WHERE id = 1")
        ).fetchone()
        if row is not None:
            cfg, stage, counts = upcast_meta_payloads(row[0], row[1], row[2], project_dir=project_dir)
            conn.execute(
                text(
                    "UPDATE meta SET draft_config_json = :cfg, stage_state_json = :stage, "
                    "table_counts_json = :counts WHERE id = 1"
                ),
                {"cfg": json.dumps(cfg), "stage": json.dumps(stage), "counts": json.dumps(counts)},
            )
    _upcast_model_versions(conn)
    _upcast_job_checkpoints(conn, project_dir)
