"""SQLAlchemy 2.0 ORM models for project.sqlite matching docs/BACKEND_SCHEMA.md."""

from datetime import UTC, datetime
from typing import Any, ClassVar

import uuid_utils
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    select,
)
from sqlalchemy.dialects.sqlite import JSON
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.types import TypeDecorator

from fused_engine import __version__
from fused_engine.logging import _utc_now as _utc_now


def _uuid7_str() -> str:
    return str(uuid_utils.uuid7())


def canonical_model_version_id(version: str) -> str:
    return f"v{version}" if version.isascii() and version.isdigit() else version


def version_variants(version: str, *, include_bare: bool = True) -> list[str]:
    raw = str(version)
    v = raw.strip() if include_bare else raw
    if not v:
        return []
    cver = canonical_model_version_id(v)
    cands = [v, cver] if include_bare else [cver, v]
    d = cver[1:] if cver[:1].lower() == "v" else cver
    if d.isascii() and d.isdigit():
        n = int(d)
        cands.extend((f"v{n}", f"v{n:04d}", *((str(n), f"{n:04d}") if include_bare else ())))
    return list(dict.fromkeys(cands))


class UTCDateTime(TypeDecorator[datetime]):
    impl, cache_ok = DateTime(timezone=True), True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        del dialect
        return None if value is None else (value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC))

    process_result_value = process_bind_param


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict[Any, Any]] = {
        str: String,
        int: Integer,
        float: Float,
        bool: Boolean,
        datetime: UTCDateTime,
        dict[str, Any]: JSON,
        list[Any]: JSON,
        list[str]: JSON,
    }


class Meta(Base):
    __tablename__ = "meta"
    __table_args__ = (CheckConstraint("id = 1", name="ck_meta_id_singleton"),)
    id: Mapped[int] = mapped_column(primary_key=True, default=1)
    schema_version: Mapped[str] = mapped_column(default="1.3.0")
    fused_version: Mapped[str] = mapped_column(default=__version__)
    draft_config_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    stage_state_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    table_counts_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    created_at: Mapped[datetime] = mapped_column(default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(default=_utc_now, onupdate=_utc_now)


class BlockingCache(Base):
    __tablename__ = "blocking_cache"
    rule_hash: Mapped[str] = mapped_column(primary_key=True)
    input_fingerprint: Mapped[str]
    est_pairs: Mapped[int | None] = mapped_column(default=None)
    largest_block_json: Mapped[dict[str, Any] | list[Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=_utc_now)


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (CheckConstraint("progress >= 0.0 AND progress <= 1.0", name="ck_job_progress_range"),)
    id: Mapped[str] = mapped_column(primary_key=True, default=_uuid7_str)
    kind: Mapped[str]
    params_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(default="queued")
    progress: Mapped[float] = mapped_column(default=0.0)
    eta_s: Mapped[int | None]
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=_utc_now)
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class JobCheckpoint(Base):
    __tablename__ = "job_checkpoints"
    __table_args__ = (UniqueConstraint("job_id", "step", "chunk_key", name="uq_job_step_chunk"),)
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    step: Mapped[str]
    chunk_key: Mapped[str]
    status: Mapped[str]
    output_path: Mapped[str]
    row_count: Mapped[int]
    duration_ms: Mapped[int]
    finished_at: Mapped[datetime] = mapped_column(default=_utc_now)


class LabelSet(Base):
    __tablename__ = "label_sets"
    id: Mapped[str] = mapped_column(primary_key=True, default=_uuid7_str)
    name: Mapped[str]
    kind: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=_utc_now)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    version: Mapped[str] = mapped_column(primary_key=True)
    parent_version: Mapped[str | None] = mapped_column(ForeignKey("model_versions.version"))
    kind: Mapped[str]
    settings_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    blocking_hash: Mapped[str] = mapped_column(default="0000000000000000")
    seed: Mapped[int] = mapped_column(default=42)
    label_set_id: Mapped[str | None] = mapped_column(ForeignKey("label_sets.id"))
    label_count: Mapped[int] = mapped_column(default=0)
    threshold_weight: Mapped[float] = mapped_column(default=0.0)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    lineage_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
    applied: Mapped[bool] = mapped_column(default=False)
    description: Mapped[str | None]
    project_id: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(default=_utc_now)


def _parse_version_num(version: str) -> int | None:
    d = version[1:] if version[:1].lower() == "v" else version
    return int(d) if d.isascii() and d.isdigit() else None


def _lookup_explicit_model_version(session: Session, raw: str) -> ModelVersion | None:
    if (
        hit := next((mv for c in version_variants(raw) if (mv := session.get(ModelVersion, c)) is not None), None)
    ) is not None:
        return hit
    if (num := _parse_version_num(raw)) is None:
        return None
    return next(
        (mv for mv in session.scalars(select(ModelVersion)) if _parse_version_num(str(mv.version)) == num), None
    )


def resolve_model_version(
    session: Session,
    version: str | int | None = None,
    *,
    fallback_active: bool = False,
    cfg_active_version: str | None = None,
) -> ModelVersion | None:
    """Resolve a ModelVersion by exact/variant ID; never falls back to active/latest when an explicit version is given (F-001)."""
    vs = str(version).strip() if version is not None else ""
    if vs:
        return _lookup_explicit_model_version(session, vs)
    if not fallback_active:
        return None
    if (applied := session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))) is not None:
        return applied
    if (cfg_v := (cfg_active_version or "").strip()) and (
        mv_cfg := _lookup_explicit_model_version(session, cfg_v)
    ) is not None:
        return mv_cfg
    return session.scalar(select(ModelVersion).order_by(ModelVersion.created_at.desc(), ModelVersion.version.desc()))


class ReviewRound(Base):
    __tablename__ = "review_rounds"
    id: Mapped[str] = mapped_column(primary_key=True, default=_uuid7_str)
    label_set_id: Mapped[str] = mapped_column(ForeignKey("label_sets.id"))
    status: Mapped[str] = mapped_column(default="in_progress")
    current_index: Mapped[int] = mapped_column(default=0)
    model_in_version: Mapped[str] = mapped_column(ForeignKey("model_versions.version"))
    model_out_version: Mapped[str | None] = mapped_column(ForeignKey("model_versions.version"))
    record_ids_json: Mapped[list[Any]] = mapped_column(default=list)
    pool_pair_flips: Mapped[int | None]
    pool_flip_rate: Mapped[float | None]
    started_at: Mapped[datetime] = mapped_column(default=_utc_now)
    finished_at: Mapped[datetime | None]
    metrics_delta_json: Mapped[dict[str, Any] | None]


class Label(Base):
    __tablename__ = "labels"
    __table_args__ = (
        Index("ix_labels_pair_created", "label_set_id", "uid_l", "src_l", "uid_r", "src_r", "created_at"),
    )
    id: Mapped[str] = mapped_column(primary_key=True, default=_uuid7_str)
    label_set_id: Mapped[str] = mapped_column(ForeignKey("label_sets.id"))
    uid_l: Mapped[str]
    src_l: Mapped[str]
    uid_r: Mapped[str]
    src_r: Mapped[str]
    clerical_match_score: Mapped[float | None]
    reviewer: Mapped[str]
    model_version: Mapped[str | None] = mapped_column(ForeignKey("model_versions.version"))
    queue_source: Mapped[str]
    scores_visible: Mapped[bool] = mapped_column(default=False)
    round_id: Mapped[str | None] = mapped_column(ForeignKey("review_rounds.id"))
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=_utc_now)


class BridgeResolution(Base):
    __tablename__ = "bridge_resolutions"
    id: Mapped[str] = mapped_column(primary_key=True, default=_uuid7_str)
    incremental_job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    uid: Mapped[str]
    src: Mapped[str]
    candidate_cluster_ids_json: Mapped[list[Any]] = mapped_column(default=list)
    status: Mapped[str] = mapped_column(default="pending")
    resolution_action: Mapped[str | None]
    target_cluster_id: Mapped[str | None]
    reviewer: Mapped[str | None]
    resolved_at: Mapped[datetime | None]


class ClusterTombstone(Base):
    __tablename__ = "cluster_tombstones"
    __table_args__ = (
        CheckConstraint("event_type IN ('merge', 'split', 'retire')", name="ck_cluster_tombstones_event_type"),
        Index("ix_cluster_tombstones_old_cluster", "old_cluster_id"),
        Index("ix_cluster_tombstones_batch", "batch_id"),
    )
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    old_cluster_id: Mapped[str]
    new_cluster_id: Mapped[str | None] = mapped_column(default=None)
    event_type: Mapped[str]
    batch_id: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=_utc_now)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(default=_utc_now)
    actor: Mapped[str]
    action: Mapped[str]
    target: Mapped[str]
    details_json: Mapped[dict[str, Any] | None]


class Synonym(Base):
    __tablename__ = "synonyms"
    __table_args__ = (
        CheckConstraint("scope IN ('global', 'project')", name="ck_synonyms_scope"),
        UniqueConstraint("category", "term", "scope", name="uq_synonyms_category_term_scope"),
        Index("ix_synonyms_category_scope", "category", "scope"),
    )
    id: Mapped[str] = mapped_column(primary_key=True, default=_uuid7_str)
    category: Mapped[str] = mapped_column(index=True)
    term: Mapped[str] = mapped_column(index=True)
    canonical: Mapped[str]
    variants_json: Mapped[list[str]] = mapped_column(default=list)
    scope: Mapped[str] = mapped_column(default="project")
    created_at: Mapped[datetime] = mapped_column(default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(default=_utc_now, onupdate=_utc_now)


def _has_src_pfx_sql(expr: str) -> str:
    return f"substr({expr}, 1, 6) = 'input_' OR substr({expr}, 1, 5) = 'norm_' OR substr({expr}, 1, 4) = 'src_'"


def _lc_norm_src_sql(col: str) -> str:
    low = f"LOWER(TRIM(COALESCE({col}, '')))"
    step = (
        "CASE WHEN substr(v, 1, 6) = 'input_' THEN substr(v, 7) "
        "WHEN substr(v, 1, 5) = 'norm_' THEN substr(v, 6) "
        "WHEN substr(v, 1, 4) = 'src_' THEN substr(v, 5) END"
    )
    cond = _has_src_pfx_sql("v")
    rec = (
        f"(WITH RECURSIVE _s(v) AS (SELECT {low} UNION ALL SELECT {step} FROM _s WHERE {cond}) "  # noqa: S608
        f"SELECT COALESCE(NULLIF(v, ''), 'default') FROM _s WHERE NOT ({cond}) LIMIT 1)"
    )
    return f"CASE WHEN {_has_src_pfx_sql(low)} THEN {rec} ELSE COALESCE(NULLIF({low}, ''), 'default') END"


_LC_COLS = "id, label_set_id, uid_l, src_l, uid_r, src_r, clerical_match_score, reviewer, model_version, queue_source, scores_visible, round_id, note, created_at"
_LC_NORM_COLS = f"id, label_set_id, uid_l, {_lc_norm_src_sql('src_l')} AS src_l, uid_r, {_lc_norm_src_sql('src_r')} AS src_r, clerical_match_score, reviewer, model_version, queue_source, scores_visible, round_id, note, created_at"
CREATE_LABELS_CURRENT_VIEW_SQL = f"""CREATE VIEW IF NOT EXISTS labels_current AS
SELECT id, label_set_id, uid_l AS unique_id_l, src_l AS source_dataset_l, uid_r AS unique_id_r, src_r AS source_dataset_r, uid_l, src_l, uid_r, src_r, clerical_match_score, reviewer, model_version, queue_source, scores_visible, round_id, note, created_at
FROM (SELECT {_LC_COLS}, ROW_NUMBER() OVER (PARTITION BY label_set_id, src_l, CAST(uid_l AS TEXT), src_r, CAST(uid_r AS TEXT) ORDER BY created_at DESC, id DESC) AS __rn
      FROM (SELECT id, label_set_id, CASE WHEN is_canon THEN uid_l ELSE uid_r END AS uid_l, CASE WHEN is_canon THEN src_l ELSE src_r END AS src_l, CASE WHEN is_canon THEN uid_r ELSE uid_l END AS uid_r, CASE WHEN is_canon THEN src_r ELSE src_l END AS src_r, clerical_match_score, reviewer, model_version, queue_source, scores_visible, round_id, note, created_at
            FROM (SELECT {_LC_COLS}, (src_l < src_r OR (src_l = src_r AND CAST(uid_l AS TEXT) <= CAST(uid_r AS TEXT))) AS is_canon
                  FROM (SELECT {_LC_NORM_COLS} FROM labels)))) WHERE __rn = 1;"""  # noqa: S608
