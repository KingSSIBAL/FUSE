"""Calibration-aware pair preview and single-pair scoring helpers for the predict router."""

from __future__ import annotations

import contextlib
import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import status

from fused_engine.api.deps import fetch_records_by_uids, get_model_version, lookup_model_version, prob
from fused_engine.api.routers.dashboard import has_blind_locked_holdout_round
from fused_engine.predict.calibration import extract_beta_calibration_params
from fused_engine.review import apply_beta_calibration
from fused_engine.schemas import ScoredPairPreviewItem, ScorePairRequest
from fused_engine.splink_layer.slt_scoring import score_pairs_wide
from fused_engine.sqlutil import canonical_source_name, reconcile_link_type, resolve_input_tables

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore


def _finite_opt(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _resolve_target_model(store: ProjectStore, model_version: str | None) -> ModelVersion | None:
    with store.get_sqlite_session() as session:
        return lookup_model_version(session, model_version) if model_version else get_model_version(session, None)


def compute_preview_calibrated_probs(
    store: ProjectStore,
    effective_ver: str | None,
    arrow_rows: Sequence[Mapping[str, Any]],
    *,
    use_beta_calibration: bool,
) -> list[float | None]:
    """Return calibrated probabilities for preview rows when enabled and beta_calibration params exist."""
    if not use_beta_calibration or not arrow_rows:
        return [None] * len(arrow_rows)
    stored = [_finite_opt(row.get("calibrated_probability")) for row in arrow_rows]
    if all(v is not None for v in stored):
        return stored
    mv = _resolve_target_model(store, effective_ver)
    beta_params = extract_beta_calibration_params(mv)
    if beta_params is None:
        return stored
    raw_probs = [float(row["match_probability"]) for row in arrow_rows]
    computed = apply_beta_calibration(raw_probs, *beta_params)
    return [sv if sv is not None else cv for sv, cv in zip(stored, computed, strict=True)]


def _lookup_pair_record(
    by_key: Mapping[tuple[str, str], dict[str, Any]], by_uid: Mapping[str, dict[str, Any]], uid: str, src: str
) -> dict[str, Any] | None:
    src_low = src.strip().lower()
    src_can = canonical_source_name(src_low)
    for (k_src, k_uid), rec in by_key.items():
        if k_uid != uid:
            continue
        k_low = k_src.strip().lower()
        if src_low in ("", "default") or k_low == src_low or canonical_source_name(k_low) == src_can:
            return rec
    return by_uid.get(uid) if src_low in ("", "default") else None


def _load_pair_records(
    con: Any, cfg: Mapping[str, Any], req: ScorePairRequest
) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    if not (input_tables := resolve_input_tables(con, dict(cfg))):
        raise prob(
            status.HTTP_409_CONFLICT,
            "NO_INPUT_TABLES",
            "No input tables registered in project.",
            "Ingest at least one source table before scoring a pair.",
        )
    by_key, by_uid, _ = fetch_records_by_uids(con, input_tables, [req.uid_l, req.uid_r], cfg=cfg)
    rec_l = _lookup_pair_record(by_key, by_uid, req.uid_l, req.src_l)
    rec_r = _lookup_pair_record(by_key, by_uid, req.uid_r, req.src_r)
    if rec_l is None or rec_r is None:
        missing = [
            f"{side} record '{uid}' (source: {src})"
            for side, rec, uid, src in (("left", rec_l, req.uid_l, req.src_l), ("right", rec_r, req.uid_r, req.src_r))
            if rec is None
        ]
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "RECORD_NOT_FOUND",
            f"Record(s) not found: {', '.join(missing)}.",
            "Verify both record IDs and source names exist in the active project.",
        )
    return input_tables, rec_l, rec_r


def score_single_pair_preview(req: ScorePairRequest, store: ProjectStore) -> ScoredPairPreviewItem:
    """Score a single pair on demand and optionally apply persisted Beta calibration."""
    with store.get_sqlite_session() as session:
        if has_blind_locked_holdout_round(session):
            raise prob(
                status.HTTP_409_CONFLICT,
                "HOLDOUT_BLIND_LOCKED",
                "Pair scoring is quarantined while a blind holdout round is in progress.",
                "Complete all clerical labels in the active holdout round to unlock pair scoring.",
            )
        mv = lookup_model_version(session, req.model_version) if req.model_version else get_model_version(session, None)
        if mv is None or not mv.settings_json:
            raise prob(
                status.HTTP_409_CONFLICT,
                "NO_TRAINED_MODEL",
                "No trained ModelVersion with settings found.",
                "Train a model before scoring a pair.",
            )
        clean_settings = {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}
        beta_params = extract_beta_calibration_params(mv) if req.use_beta_calibration else None
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        cfg = store.read_config()
        input_tables, rec_l, rec_r = _load_pair_records(con, cfg, req)
        temp_dir = store.project_dir / "temp" if not store.in_memory else Path(tempfile.gettempdir())
        eff_lt = reconcile_link_type(clean_settings, cfg, len(set(input_tables.values())))
        try:
            scored_list = score_pairs_wide(
                con,
                {**clean_settings, "link_type": eff_lt},
                temp_dir,
                [(rec_l, rec_r)],
                input_tables=input_tables,
                cfg=cfg,
            )
        except Exception as exc:
            raise prob(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "PAIR_SCORING_FAILED",
                f"Failed to score pair: {exc}",
                "Verify model settings and comparison columns match the ingested tables.",
            ) from exc
    row = scored_list[0] if scored_list else {}
    mw = _finite_opt(row.get("match_weight")) or 0.0
    mp = _finite_opt(row.get("match_probability"))
    if mp is None:
        mp = 1.0 / (1.0 + math.pow(2.0, -max(-1000.0, min(1000.0, mw))))
    cal_p = apply_beta_calibration([mp], *beta_params)[0] if beta_params is not None else None
    return ScoredPairPreviewItem(
        join_key_l=req.uid_l,
        join_key_r=req.uid_r,
        match_weight=mw,
        match_probability=mp,
        source_dataset_l=req.src_l,
        source_dataset_r=req.src_r,
        calibrated_probability=cal_p,
    )
