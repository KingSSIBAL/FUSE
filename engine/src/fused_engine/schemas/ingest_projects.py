"""Strict FuseBaseModel DTOs for Stage 0 (Projects) and Stage 1 (Sources, Libraries)."""

from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, ConfigDict, Field

from fused_engine.schemas import BlockingRule, ComparisonConfig, FuseBaseModel, MacroDefinition, ProjectStatusResponse, ProjectSummary, SourceConfigEntry, SynonymEntry


class SourceMappingUpdateResponse(FuseBaseModel):
    status: Literal["updated"] = "updated"
    source_name: str
    mapping: dict[str, str] = Field(default_factory=dict)


class SourceUniqueIdUpdateResponse(FuseBaseModel):
    status: Literal["updated"] = "updated"
    source_name: str
    unique_id_col: str


class SourceTruthColumnUpdateResponse(FuseBaseModel):
    status: Literal["updated"] = "updated"
    source_name: str
    truth_col: str | None = None


class LibraryCsvImportResponse(FuseBaseModel):
    status: Literal["imported"] = "imported"
    category: str
    count: int = Field(..., ge=0)


class SourceCatalogEntry(SourceConfigEntry):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, validate_assignment=True, allow_inf_nan=False)

    path: str | None = None
    parquet_path: str | None = None
    format: str | None = None
    column_count: int | None = Field(default=None, ge=0)
    column_schema: dict[str, str] | None = Field(default=None, validation_alias=AliasChoices("column_schema", "schema"), serialization_alias="schema")
    ground_truth_columns: list[str] | None = None
    file_size_bytes: int | None = Field(default=None, ge=0)
    ingested_at: str | None = None
    status: str | None = None
    table: str | None = None
    table_name: str | None = None
    alias: str | None = None
    incremental_delta: bool | None = None


class ProjectDetailSummary(ProjectSummary):
    updated_at: str | None = None
    link_mode: str = "dedupe_only"
    row_count: int = Field(default=0, ge=0)
    label_count: int = Field(default=0, ge=0)
    has_sources: bool = False
    is_profiled: bool = False
    is_normalized: bool = False
    has_model: bool = False
    active_model_version: str | None = None
    is_model_applied: bool = False
    has_predictions: bool = False
    has_clusters: bool = False


class ProjectStatusDetailResponse(ProjectStatusResponse):
    link_mode: str = "dedupe_only"
    total_rows: int = Field(default=0, ge=0)
    labels_count: int = Field(default=0, ge=0)
    label_count: int = Field(default=0, ge=0)
    has_sources: bool = False
    is_profiled: bool = False
    is_normalized: bool = False
    has_model: bool = False
    active_model_version: str | None = None
    is_model_applied: bool = False
    has_predictions: bool = False
    has_clusters: bool = False
    updated_at: str | None = None


class ProjectConfigDetailResponse(FuseBaseModel):
    name: str
    description: str = ""
    link_mode: str = "dedupe"
    unique_id_column_name: str | None = None
    active_model_version: str | None = None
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
