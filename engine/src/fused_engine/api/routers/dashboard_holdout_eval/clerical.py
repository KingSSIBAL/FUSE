"""SQLite clerical label truth-space and unfloored Linker clerical KPI helpers."""

from __future__ import annotations

import contextlib
import sys
import uuid
from typing import TYPE_CHECKING, Any

import duckdb
import pyarrow as pa
from sqlalchemy import select

from fused_engine.api.routers.dashboard_holdout_context import (
    _HOLDOUT_CACHE_LOCK,
    _HOLDOUT_SCORED_CACHE,
    HoldoutEvalContext,
    load_sqlite_label_rows,
    logger,
)
from fused_engine.api.routers.dashboard_holdout_eval.linker_scoring import (
    _build_scored_labels_join_sql,
    _holdout_cache_key,
    _holdout_linker_and_labels,
)
from fused_engine.splink_layer.training import (
    compute_splink_truth_space_from_scored,
    extract_truth_space_metrics_at_threshold,
    score_holdout_labels_with_linker,
)
from fused_engine.sqlutil import (
    canonical_source_name,
    escape_identifier,
    preferred_uid_from_cfg,
    reconcile_link_type,
    resolve_input_tables,
)
from fused_engine.storage.models import ModelVersion
from fused_engine.storage.store import find_scored_source_for_con

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.store import ProjectStore


def _pkg_score_holdout() -> Any:
    pkg = sys.modules.get("fused_engine.api.routers.dashboard_holdout_eval")
    return getattr(pkg, "score_holdout_labels_with_linker", score_holdout_labels_with_linker)


@contextlib.contextmanager
def sqlite_labels_predictions_sql(
    db: DuckCon,
    session: Any,
    scored_src: str = '"scored_pairs"',
    *,
    label_set_id: str | None = None,
    require_positive: bool = False,
    preferred_uid: str | None = None,
    include_ids: bool = False,
) -> Iterator[str | None]:
    active_lsid = label_set_id
    if (
        active_lsid is None
        and (mv := session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True))))
        and mv.label_set_id
    ):
        active_lsid = mv.label_set_id
    lbl_rows = load_sqlite_label_rows(session, active_lsid)
    if not lbl_rows or (require_positive and not any(float(r[2]) > 0.0 for r in lbl_rows)):
        yield None
        return
    tbl_alias = f"_fuse_dash_labels_{uuid.uuid4().hex[:8]}"
    db.register(
        tbl_alias,
        pa.table(
            {
                "_lbl_id": list(range(len(lbl_rows))),
                "uid_l": [str(r[0]) for r in lbl_rows],
                "uid_r": [str(r[1]) for r in lbl_rows],
                "src_l": [str(r[3] or "") for r in lbl_rows],
                "src_r": [str(r[4] or "") for r in lbl_rows],
                "clerical_match_score": [float(r[2]) for r in lbl_rows],
            }
        ),
    )
    try:
        yield _build_scored_labels_join_sql(
            db, scored_src, escape_identifier(tbl_alias), preferred_uid, include_band=False, include_ids=include_ids
        )
    finally:
        with contextlib.suppress(Exception):
            db.unregister(tbl_alias)


def compute_metrics_from_sqlite_labels(
    con: DuckCon,
    session: Any,
    threshold_w: float,
    label_set_id: str | None = None,
    *,
    scored_src: str = '"scored_pairs"',
    preferred_uid: str | None = None,
) -> dict[str, float]:
    fallback_zero = {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "f0_5": 0.0,
        "f2": 0.0,
        "mcc": 0.0,
        "pr_auc": 0.0,
        "max_f1": 0.0,
        "optimal_threshold_weight": float(threshold_w),
    }
    with sqlite_labels_predictions_sql(
        con, session, scored_src, label_set_id=label_set_id, require_positive=True, preferred_uid=preferred_uid
    ) as sql:
        if not sql:
            return fallback_zero
        try:
            return extract_truth_space_metrics_at_threshold(
                compute_splink_truth_space_from_scored(con, sql, total_labels=None, match_weight_round_to_nearest=None),
                threshold_weight=threshold_w,
            )
        except Exception:
            return fallback_zero


def _effective_clerical_lsid(session: Any, mv: ModelVersion | None, label_set_id: str | None) -> str | None:
    if label_set_id is not None:
        return label_set_id
    if mv is not None and mv.label_set_id:
        return mv.label_set_id
    applied = session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
    return applied.label_set_id if applied and applied.label_set_id else None


def truth_space_from_scored_rows(con: DuckCon, scored_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not scored_rows:
        return []
    tbl_alias = f"_fuse_cl_sc_{uuid.uuid4().hex[:8]}"
    schema = pa.schema(
        [
            ("clerical_match_score", pa.float64()),
            ("found_by_blocking_rules", pa.bool_()),
            ("match_weight", pa.float64()),
        ]
    )
    con.register(tbl_alias, pa.Table.from_pylist([{k: r[k] for k in schema.names} for r in scored_rows], schema=schema))
    try:
        q_sc = escape_identifier(tbl_alias)
        return compute_splink_truth_space_from_scored(
            con,
            f"SELECT clerical_match_score, found_by_blocking_rules, match_weight FROM {q_sc}",  # noqa: S608
            total_labels=None,
            match_weight_round_to_nearest=None,
        )
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tbl_alias)


def _run_unfloored_clerical_linker(
    con: DuckCon,
    store: ProjectStore,
    mv: ModelVersion | None,
    clean_settings: dict[str, Any],
    cfg: Mapping[str, Any],
    input_tables: dict[str, str],
    cler_ctx: HoldoutEvalContext,
) -> list[dict[str, Any]] | None:
    eff_lt = reconcile_link_type(clean_settings, cfg, len(input_tables))
    ckey = _holdout_cache_key(store, mv, clean_settings, input_tables, eff_lt, cler_ctx)
    with _HOLDOUT_CACHE_LOCK:
        cached = _HOLDOUT_SCORED_CACHE.get(ckey)
    if cached is not None:
        return cached
    single_src = canonical_source_name(next(iter(input_tables)), lower=True) if len(input_tables) == 1 else None
    try:
        with _holdout_linker_and_labels(con, store, clean_settings, cfg, input_tables, cler_ctx, single_src) as (
            linker,
            lbl_tbl,
        ):
            scored_rows: list[dict[str, Any]] = _pkg_score_holdout()(linker, lbl_tbl, cutpoints=[])
    except (KeyboardInterrupt, SystemExit, duckdb.InterruptException):
        raise
    except Exception:
        logger.debug("Unfloored Linker clerical evaluation failed; falling back to scored source.", exc_info=True)
        return None
    if not scored_rows:
        return None
    with _HOLDOUT_CACHE_LOCK:
        if len(_HOLDOUT_SCORED_CACHE) >= 16:
            _HOLDOUT_SCORED_CACHE.pop(next(iter(_HOLDOUT_SCORED_CACHE)))
        _HOLDOUT_SCORED_CACHE[ckey] = scored_rows
    return scored_rows


def score_clerical_labels_unfloored(
    con: DuckCon,
    store: ProjectStore,
    session: Any,
    mv: ModelVersion | None,
    cfg: Mapping[str, Any],
    label_set_id: str | None,
    *,
    require_positive: bool = False,
) -> list[dict[str, Any]] | None:
    active_lsid = _effective_clerical_lsid(session, mv, label_set_id)
    lbl_rows = load_sqlite_label_rows(session, active_lsid)
    if not lbl_rows or (require_positive and not any(float(r[2]) > 0.0 for r in lbl_rows)):
        return []
    clean_settings = (
        {k: v for k, v in (mv.settings_json or {}).items() if not str(k).startswith("__fuse_")}
        if mv is not None
        else {}
    )
    if not clean_settings.get("comparisons"):
        return None
    input_tables = resolve_input_tables(con, dict(cfg))
    if not input_tables:
        return None
    rows = [(str(r[0]), str(r[1]), float(r[2]), str(r[3] or ""), str(r[4] or "")) for r in lbl_rows]
    cler_ctx = HoldoutEvalContext(
        round_id=None,
        label_set_id=f"clerical:{active_lsid or 'all'}",
        cutpoints=[],
        band_populations=[],
        pair_band_ci={},
        rows=rows,
    )
    return _run_unfloored_clerical_linker(con, store, mv, clean_settings, cfg, input_tables, cler_ctx)


def evaluate_clerical_kpis(
    con: DuckCon,
    store: ProjectStore,
    session: Any,
    mv: ModelVersion | None,
    cfg: Mapping[str, Any],
    mv_version: str | None,
    label_set_id: str | None,
    threshold_w: float,
    full_scored_src: str | None,
) -> dict[str, float] | None:
    if (
        unfl := score_clerical_labels_unfloored(con, store, session, mv, cfg, label_set_id, require_positive=True)
    ) is not None:
        return extract_truth_space_metrics_at_threshold(
            truth_space_from_scored_rows(con, unfl), threshold_weight=threshold_w
        )
    lbl_src = full_scored_src or find_scored_source_for_con(
        con, store, mv_version, fallback_any=mv_version is None, include_pool=True
    )
    if not lbl_src:
        return None
    return compute_metrics_from_sqlite_labels(
        con,
        session,
        threshold_w,
        label_set_id=label_set_id,
        scored_src=lbl_src,
        preferred_uid=preferred_uid_from_cfg(cfg),
    )
