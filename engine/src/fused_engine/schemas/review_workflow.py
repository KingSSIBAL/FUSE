"""Strict Pydantic V2 schemas for clerical review rounds, labeling, holdout sampling, and worksheets."""

from typing import Literal

from pydantic import Field

from .common import CoercedJsonValue, FuseBaseModel

QueueSourceKind = Literal["manual", "uncertain", "random", "suspicious", "simulation", "imported", "holdout", "bridge"]


class LabelSetCreateRequest(FuseBaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    kind: Literal["human", "simulation", "imported", "holdout"] = "human"


class LabelSetSummary(FuseBaseModel):
    id: str
    name: str
    kind: str
    created_at: str


class ReviewRoundCreateRequest(FuseBaseModel):
    label_set_id: str = Field(..., min_length=1)
    sample_size: int = Field(default=10, ge=1, le=1000)
    mix_uncertain: float = Field(default=0.7, ge=0.0, le=1.0)
    mix_random: float = Field(default=0.2, ge=0.0, le=1.0)
    mix_suspicious: float = Field(default=0.1, ge=0.0, le=1.0)
    sampling_strategy: Literal["cte", "oasis"] = "cte"
    ltt_clerical_only: bool = False


class ReviewRoundResponse(FuseBaseModel):
    id: str
    label_set_id: str
    label_set_kind: str | None = None
    model_in_version: str
    model_out_version: str | None = None
    status: str = "in_progress"
    current_index: int = Field(default=0, ge=0)
    labeled_count: int | None = Field(default=None, ge=0)
    record_ids: list[str | int]
    pool_pair_flips: int | None = Field(default=None, ge=0)
    pool_flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    started_at: str
    finished_at: str | None = None
    metrics_delta: dict[str, CoercedJsonValue] | None = None


class ReviewCursorUpdateRequest(FuseBaseModel):
    current_index: int = Field(..., ge=0)
    status: Literal["in_progress", "completed", "paused", "aborted"] | None = None


class LabelSubmitResponse(FuseBaseModel):
    status: str = "saved"
    label_id: str | int


class LabelImportRequest(FuseBaseModel):
    file_path: str = Field(..., min_length=1)
    uid_l_col: str = Field(default="unique_id_l", min_length=1)
    uid_r_col: str = Field(default="unique_id_r", min_length=1)
    score_col: str | None = "clerical_match_score"
    src_l_col: str | None = None
    src_r_col: str | None = None
    positive_only: bool = False
    label_set_name: str = Field(default="imported_labels", min_length=1, max_length=255)
    kind: Literal["imported", "holdout"] = "imported"
    round_id: str | None = None


class LabelImportResponse(FuseBaseModel):
    status: str = "imported"
    label_set_id: str
    imported_count: int = Field(..., ge=0)
    skipped_count: int = Field(default=0, ge=0)
    positive_count: int = Field(..., ge=0)
    negative_count: int = Field(..., ge=0)


class HoldoutSampleRequest(FuseBaseModel):
    n_per_band: int = Field(default=250, ge=1, le=2500)
    cutpoints: list[float] = Field(default_factory=lambda: [-4.0, 0.0, 4.0], min_length=3, max_length=3)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    model_version: str | None = None
    label_set_name: str = Field(default="Measuring Dataset (Holdout)", min_length=1, max_length=255)
    force_resample: bool = False


class WorksheetExportRequest(FuseBaseModel):
    destination_path: str | None = None
    format: Literal["xlsx", "csv"] | None = None


class WorksheetExportResponse(FuseBaseModel):
    status: str = "exported"
    round_id: str
    path: str
    format: Literal["xlsx", "csv"]
    row_count: int = Field(..., ge=0)
    columns: list[str] = Field(default_factory=list)


class ReviewTicketResponse(FuseBaseModel):
    ticket_id: str
    nonce: str = ""
    url: str
    expires_in_s: int = Field(default=60, ge=1, le=86400)


class ReviewLabelSubmitRequest(FuseBaseModel):
    label_set_id: str = Field(..., min_length=1)
    round_id: str | None = None
    uid_l: str = Field(..., min_length=1)
    src_l: str = Field(..., min_length=1)
    uid_r: str = Field(..., min_length=1)
    src_r: str = Field(..., min_length=1)
    clerical_match_score: float | None = Field(default=None, ge=0.0, le=1.0)
    reviewer: str = Field(default="reviewer", min_length=1, max_length=255)
    queue_source: QueueSourceKind = "manual"
    model_version: str | None = None
    scores_visible: bool = False
    note: str | None = Field(default=None, max_length=2000)


class OasisActiveInferenceMetrics(FuseBaseModel):
    precision: float = Field(default=0.0, ge=0.0, le=1.0)
    recall: float = Field(default=0.0, ge=0.0, le=1.0)
    f1: float = Field(default=0.0, ge=0.0, le=1.0)
    tp: float = Field(default=0.0, ge=0.0)
    fp: float = Field(default=0.0, ge=0.0)
    fn: float = Field(default=0.0, ge=0.0)
    total_matches: float = Field(default=0.0, ge=0.0)
    sample_size: int = Field(default=0, ge=0)
    population_size: int = Field(default=0, ge=0)


class ReviewRoundDetailResponse(ReviewRoundResponse):
    is_holdout: bool = False
    oasis_metrics: OasisActiveInferenceMetrics | None = None


class HoldoutSampleDetailResponse(FuseBaseModel):
    status: Literal["ready", "queued"]
    job_id: str | None = None
    round_id: str | None = None
    label_set_id: str | None = None
    round: ReviewRoundDetailResponse | None = None
    cutpoints: list[float] = Field(default_factory=lambda: [-4.0, 0.0, 4.0])
    N_h: list[int] = Field(default_factory=list)
    n_sampled: list[int] = Field(default_factory=list)
    total_sampled: int = Field(default=0, ge=0)
    message: str = ""


class ReviewRoundHistoryItem(FuseBaseModel):
    round_id: str
    round_number: int = Field(..., ge=1)
    label_set_id: str
    label_set_kind: str | None = None
    is_holdout: bool = False
    status: str
    model_in_version: str
    model_out_version: str | None = None
    labeled_count: int = Field(default=0, ge=0)
    pool_pair_flips: int | None = Field(default=None, ge=0)
    pool_flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    f1: float | None = Field(default=None, ge=0.0, le=1.0)
    delta_f1: float | None = Field(default=None, ge=-1.0, le=1.0)
    started_at: str
    finished_at: str | None = None
