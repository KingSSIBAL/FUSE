"""Strict Pydantic V2 schemas for clusters, bridges, charts, tombstones, survivorship, and exports."""

from typing import Literal, overload

from pydantic import Field

from .common import CoercedJsonValue, FuseBaseModel
from .project_config import SurvivorshipConfig


class ClusterMetricsResponse(FuseBaseModel):
    total_clusters: int = Field(default=0, ge=0)
    singletons: int = Field(default=0, ge=0)
    multi_record_clusters: int = Field(default=0, ge=0)
    max_cluster_size: int = Field(default=0, ge=0)
    size_histogram: dict[str, int] = Field(default_factory=dict)
    suspicious_clusters: list[dict[str, CoercedJsonValue]] = Field(default_factory=list)
    ktruss_hairball_count: int = Field(default=0, ge=0)
    min_maxst_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ClusterDensitySummary(FuseBaseModel):
    mean_density: float = Field(default=1.0, ge=0.0, le=1.0)
    min_density: float = Field(default=1.0, ge=0.0, le=1.0)
    max_density: float = Field(default=1.0, ge=0.0, le=1.0)


class ClusterMetricsDetailResponse(ClusterMetricsResponse):
    density_summary: ClusterDensitySummary = Field(default_factory=ClusterDensitySummary)


class ClusterSummaryItem(FuseBaseModel):
    cluster_id: str
    size: int = Field(..., ge=0)
    density: float = Field(..., ge=0.0, le=1.0)
    is_oversized_hairball: bool = False
    is_ktruss_hairball: bool = False
    maxst_bottleneck_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    canonical_label: str | None = None
    min_weight: float | None = None
    max_weight: float | None = None
    mean_weight: float | None = None

    @overload
    def __getitem__(self, key: Literal["cluster_id"]) -> str: ...
    @overload
    def __getitem__(self, key: Literal["size"]) -> int: ...
    @overload
    def __getitem__(self, key: Literal["density"]) -> float: ...
    @overload
    def __getitem__(self, key: Literal["is_oversized_hairball", "is_ktruss_hairball"]) -> bool: ...
    @overload
    def __getitem__(self, key: Literal["canonical_label"]) -> str | None: ...
    @overload
    def __getitem__(
        self, key: Literal["min_weight", "max_weight", "mean_weight", "maxst_bottleneck_confidence"]
    ) -> float | None: ...
    @overload
    def __getitem__(self, key: str) -> object: ...

    def __getitem__(self, key: str) -> object:
        if key in type(self).model_fields:
            return getattr(self, key)
        raise KeyError(key)


class ClusterDetailResponse(FuseBaseModel):
    cluster_id: str
    records: list[dict[str, CoercedJsonValue]] = Field(default_factory=list)
    edges: list[dict[str, CoercedJsonValue]] = Field(default_factory=list)
    total_records: int = Field(default=0, ge=0)
    total_edges: int = Field(default=0, ge=0)
    records_truncated: bool = False
    edges_truncated: bool = False
    is_ktruss_hairball: bool = False
    maxst_bottleneck_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    min_weight: float | None = None
    max_weight: float | None = None
    mean_weight: float | None = None

    @overload
    def __getitem__(self, key: Literal["cluster_id"]) -> str: ...
    @overload
    def __getitem__(self, key: Literal["records", "edges"]) -> list[dict[str, CoercedJsonValue]]: ...
    @overload
    def __getitem__(self, key: Literal["total_records", "total_edges"]) -> int: ...
    @overload
    def __getitem__(self, key: Literal["records_truncated", "edges_truncated", "is_ktruss_hairball"]) -> bool: ...
    @overload
    def __getitem__(
        self, key: Literal["min_weight", "max_weight", "mean_weight", "maxst_bottleneck_confidence"]
    ) -> float | None: ...
    @overload
    def __getitem__(self, key: str) -> object: ...

    def __getitem__(self, key: str) -> object:
        if key in type(self).model_fields:
            return getattr(self, key)
        raise KeyError(key)


class ModelComparisonResponse(FuseBaseModel):
    left_version: str
    right_version: str
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    parameter_diffs: dict[str, CoercedJsonValue] = Field(default_factory=dict)


class ExportRequest(FuseBaseModel):
    destination_path: str = Field(..., min_length=1)
    table_name: str | None = None
    export_type: Literal["clusters", "pairs", "labels", "golden_records", "posterior_mi"] = "clusters"
    format: Literal["parquet", "csv", "xlsx"] = "parquet"
    model_version: str | None = None
    columns: list[str] | None = None
    where_clause: str | None = None
    sanitize_formulas: bool = True
    mi_imputations: int = Field(default=20, ge=2, le=100)
    include_conflict_audit: bool | None = None


class ModelPackageResponse(FuseBaseModel):
    model_version: str
    splink_settings: dict[str, CoercedJsonValue]
    macros_config: list[dict[str, CoercedJsonValue]]
    libraries_snapshot: list[dict[str, CoercedJsonValue]]
    exported_at: str
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    settings_hash16: str = ""
    splink_version: str = "5.0.0"
    duckdb_version: str = "1.5.6"


class IncrementalMatchRequest(FuseBaseModel):
    file_path: str = ""
    source_name: str = Field(..., min_length=1)
    model_version: str | None = None


class BridgeItemResponse(FuseBaseModel):
    id: str
    record_id: str
    source_dataset: str = ""
    candidate_cluster_ids: list[str]
    match_weights: dict[str, float]
    model_version: str | None = None
    created_at: str


class BridgeResolveRequest(FuseBaseModel):
    action: Literal["merge", "attach", "new_cluster"]
    target_cluster_id: str | None = None


class BridgeResolveResponse(FuseBaseModel):
    bridge_id: str
    status: str = "resolved"


class ChartCatalogItem(FuseBaseModel):
    kind: str
    description: str
    required_params: list[str] = Field(default_factory=list)


class ChartResponse(FuseBaseModel):
    kind: str
    spec: dict[str, CoercedJsonValue]


class ClusterTombstoneItem(FuseBaseModel):
    id: int = Field(..., ge=1)
    old_cluster_id: str
    new_cluster_id: str | None = None
    event_type: Literal["merge", "split", "retire"]
    batch_id: str
    created_at: str


class DriftFeatureScore(FuseBaseModel):
    feature: str
    weight: float = Field(..., ge=0.0)


class DriftTelemetrySummary(FuseBaseModel):
    steps: int = Field(default=0, ge=0)
    e_value: float = Field(default=1.0, ge=0.0)
    wealth: float = Field(default=1.0, ge=0.0)
    log_wealth: float = 0.0
    alarm_threshold: float = Field(default=20.0, gt=0.0)
    accuracy: float = Field(default=0.5, ge=0.0, le=1.0)
    alarmed: bool = False
    pool_exhausted: bool = False
    online_em_m_hat: float | None = Field(default=None, ge=0.0, le=1.0)
    online_em_accepted: bool | None = None
    prior_shift_bits: float = 0.0
    top_drift_features: list[DriftFeatureScore] = Field(default_factory=list)
    updated_at: str | None = None


class TombstonesResponse(FuseBaseModel):
    items: list[ClusterTombstoneItem] = Field(default_factory=list)
    total: int = Field(default=0, ge=0)
    drift_telemetry: DriftTelemetrySummary | None = None


class SurvivorshipConflictEntry(FuseBaseModel):
    column: str
    strategy: str
    chosen: CoercedJsonValue = None
    candidates: list[CoercedJsonValue] = Field(default_factory=list)


class SurvivorshipPreviewItem(FuseBaseModel):
    cluster_id: str
    cluster_size: int = Field(..., ge=1)
    golden_record: dict[str, CoercedJsonValue] = Field(default_factory=dict)
    conflict_count: int = Field(default=0, ge=0)
    conflicts: list[SurvivorshipConflictEntry] = Field(default_factory=list)


class SurvivorshipConfigResponse(FuseBaseModel):
    config: SurvivorshipConfig
    available_columns: list[str] = Field(default_factory=list)
    available_sources: list[str] = Field(default_factory=list)
    preview: list[SurvivorshipPreviewItem] = Field(default_factory=list)
