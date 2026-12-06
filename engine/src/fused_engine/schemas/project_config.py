"""Typed ProjectConfigV1 schema and deterministic v0.4 -> v0.5 upcaster."""

from __future__ import annotations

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

CURRENT_CONFIG_SCHEMA_VERSION: Literal["0.5.0"] = "0.5.0"
_SUPPORTED_UPCAST_VERSIONS = frozenset({"", "0.4", "0.4.0", "0.5", "0.5.0"})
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
    schema_version: Literal["0.5.0"] = CURRENT_CONFIG_SCHEMA_VERSION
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


def upcast_project_config(raw: dict[str, JsonValue]) -> ProjectConfigV1:
    """Deterministically upcast a legacy v0.4 untyped project config dict to ProjectConfigV1."""
    raw_ver = raw.get("schema_version")
    ver_str = "" if raw_ver is None else str(raw_ver).strip()
    if ver_str not in _SUPPORTED_UPCAST_VERSIONS:
        raise ValueError(
            f"Unsupported project config schema_version '{ver_str}' (expected <= {CURRENT_CONFIG_SCHEMA_VERSION})."
        )
    normalized: dict[str, JsonValue] = {
        k: (_NONE_DEFAULTS[k] if v is None and k in _NONE_DEFAULTS else v)
        for k, v in raw.items()
        if k in _KNOWN_CONFIG_FIELDS
    }
    normalized["schema_version"] = CURRENT_CONFIG_SCHEMA_VERSION
    return ProjectConfigV1.model_validate(normalized)
