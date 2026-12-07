"""Typed ProjectConfigV1 schema (frozen 1.0.0) and deterministic v0.3/v0.4/v0.5 -> 1.0.0 upcaster."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, JsonValue

from fused_engine.schemas import (
    BlockingRule,
    CoercedJsonValue,
    ComparisonConfig,
    FuseBaseModel,
    MacroDefinition,
    SynonymEntry,
)
from fused_engine.schemas.ingest_projects import SourceCatalogEntry

CURRENT_CONFIG_SCHEMA_VERSION: Literal["1.0.0"] = "1.0.0"
_SOURCE_PATH_KEYS = ("path", "parquet_path", "file_path")
_NONE_DEFAULTS: dict[str, JsonValue] = {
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

SurvivorshipStrategy = Literal["medoid", "fd_mpd", "source_priority", "most_frequent", "most_complete", "most_recent"]


class MetablockingConfig(FuseBaseModel):
    enabled: bool = False
    method: Literal["arcs_rcnp", "cbs_cnp"] = "arcs_rcnp"
    k: int = Field(default=15, ge=1, le=500)
    max_block_size: int = Field(default=400, ge=2, le=50_000)
    weighting_scheme: Literal["cbs", "jaccard", "ecbs", "js", "arcs"] = "cbs"
    pruning_method: Literal["wep", "cep", "wnp", "cnp"] = "wep"
    top_k: int | None = Field(default=None, ge=1, le=50_000)


class LttConfig(FuseBaseModel):
    enabled: bool = False
    lower_threshold: float | None = None
    upper_threshold: float | None = None
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class SurvivorshipConfig(FuseBaseModel):
    enabled: bool = False
    default_strategy: SurvivorshipStrategy = "medoid"
    source_priority: list[str] = Field(default_factory=list)
    column_strategies: dict[str, SurvivorshipStrategy] = Field(default_factory=dict)
    fd_groups: list[list[str]] = Field(default_factory=list)
    conflict_audit: bool = True


class ProjectConfigV1(FuseBaseModel):
    schema_version: Literal["1.0.0"] = CURRENT_CONFIG_SCHEMA_VERSION
    name: str = "Untitled Project"
    description: str = ""
    link_mode: str = "dedupe"
    unique_id_column_name: str | None = None
    active_model_version: str | None = None
    active_blocking_hash: str | None = None
    sources: list[SourceCatalogEntry] = Field(default_factory=list)
    macros: list[MacroDefinition] = Field(default_factory=list)
    blocking: list[BlockingRule] = Field(default_factory=list)
    comparisons: list[ComparisonConfig] = Field(default_factory=list)
    deterministic_matching_rules: list[str] = Field(default_factory=list)
    libraries: list[SynonymEntry] = Field(default_factory=list)
    semantic_types: dict[str, str] = Field(default_factory=dict)
    governor_memory_limit_mb: int | None = None
    governor_threads: int | None = None
    default_reviewer: str = "reviewer"
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    calibration: dict[str, CoercedJsonValue] | None = None
    metablocking: MetablockingConfig | None = None
    ltt: LttConfig | None = None
    survivorship: SurvivorshipConfig | None = None


_KNOWN_CONFIG_FIELDS = frozenset(ProjectConfigV1.model_fields)


def _is_supported_config_version(ver_str: str) -> bool:
    if ver_str in {"", "1.0", "1.0.0"}:
        return True
    parts = [p.strip() for p in ver_str.split(".")]
    if len(parts) not in (2, 3) or any(not p or not (p.isascii() and p.isdigit()) for p in parts):
        return False
    nums = tuple(int(p) for p in parts)
    return nums[0] == 0 and nums[1] in (3, 4, 5)


def _normalize_source_path(raw: str, project_dir: Path | None) -> str:
    cleaned = raw.strip()
    if not cleaned:
        return raw
    cand = Path(cleaned)
    if cand.is_absolute():
        if project_dir is not None:
            try:
                return cand.resolve().relative_to(project_dir.resolve()).as_posix()
            except ValueError:
                return cleaned
        return cleaned
    posix = cleaned.replace("\\", "/")
    return posix[2:] if posix.startswith("./") else posix


def _normalize_sources(raw_sources: JsonValue, project_dir: Path | None) -> JsonValue:
    if not isinstance(raw_sources, list):
        return raw_sources
    out: list[JsonValue] = []
    for entry in raw_sources:
        if not isinstance(entry, dict):
            out.append(entry)
            continue
        updated = dict(entry)
        for key in _SOURCE_PATH_KEYS:
            val = updated.get(key)
            if isinstance(val, str):
                updated[key] = _normalize_source_path(val, project_dir)
        out.append(updated)
    return out


def upcast_project_config(raw: dict[str, JsonValue], *, project_dir: Path | None = None) -> ProjectConfigV1:
    """Deterministically upcast a legacy v0.3/v0.4/v0.5 project config dict to frozen ProjectConfigV1 (1.0.0)."""
    raw_ver = raw.get("schema_version")
    ver_str = "" if raw_ver is None else str(raw_ver).strip()
    if not _is_supported_config_version(ver_str):
        raise ValueError(
            f"Unsupported project config schema_version '{ver_str}' (expected <= {CURRENT_CONFIG_SCHEMA_VERSION})."
        )
    normalized: dict[str, JsonValue] = {
        k: (_NONE_DEFAULTS[k] if v is None and k in _NONE_DEFAULTS else v)
        for k, v in raw.items()
        if k in _KNOWN_CONFIG_FIELDS
    }
    if "sources" in normalized:
        normalized["sources"] = _normalize_sources(normalized["sources"], project_dir)
    normalized["schema_version"] = CURRENT_CONFIG_SCHEMA_VERSION
    return ProjectConfigV1.model_validate(normalized)
