"""Project format manifest (manifest.json) creation and fail-closed version validation."""

from __future__ import annotations

import json
import uuid
from contextlib import suppress
from typing import TYPE_CHECKING

from fused_engine import __version__
from fused_engine.errors import FuseProblemError
from fused_engine.sqlutil import replace_atomic

if TYPE_CHECKING:
    from pathlib import Path

CURRENT_FORMAT_VERSION = "0.5.0"
MANIFEST_FILENAME = "manifest.json"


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
    """Validate existing manifest.json (failing closed if format_version > current) or create one."""
    if (existing := validate_existing_manifest(project_dir, format_version=format_version)) is not None:
        return existing
    payload = {"format_version": format_version, "app_version": app_version, "schema_version": schema_version}
    _write_manifest_atomic(project_dir / MANIFEST_FILENAME, payload)
    return payload
