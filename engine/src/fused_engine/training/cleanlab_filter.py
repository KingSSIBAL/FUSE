"""Opt-in Cleanlab confident-learning mislabel filtering for active-learning retraining."""

from __future__ import annotations

import contextlib
import math
import uuid
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.review import detect_noisy_labels_confident_learning
from fused_engine.splink_layer.em import CLERICAL_MATCH_THRESHOLD
from fused_engine.splink_layer.slt_scoring import score_pairs_wide

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


def _uid_col_from_labels(con: Any, labels_tbl: str, settings_dict: Mapping[str, Any]) -> tuple[str, str, list[str]]:
    cols = su.describe_cols(con, labels_tbl)
    pref = str(settings_dict.get("unique_id_column_name") or "unique_id")
    ul = su.resolve_pair_id_col(cols, "l", preferred_uid=pref, default="unique_id_l") or "unique_id_l"
    ur = su.resolve_pair_id_col(cols, "r", preferred_uid=pref, default="unique_id_r") or "unique_id_r"
    return ul, ur, cols


def _fetch_records_map(
    con: Any, aligned_tables: Mapping[str, str], uids_needed: set[str], uid_col: str
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]]]:
    by_src: dict[tuple[str, str], dict[str, Any]] = {}
    by_uid: dict[str, dict[str, Any]] = {}
    if not uids_needed:
        return by_src, by_uid
    uid_list = sorted(uids_needed)
    for src_alias, tbl in aligned_tables.items():
        cols = su.describe_cols(con, tbl)
        col_map = {c.lower(): c for c in cols}
        actual_uid = col_map.get(uid_col.lower()) or col_map.get("unique_id") or (cols[0] if cols else None)
        if not actual_uid:
            continue
        sel_cols = ", ".join(su.escape_identifier(c) for c in cols)
        q_tbl, q_uid = su.escape_identifier(tbl), su.escape_identifier(actual_uid)
        rel = con.execute(
            f"SELECT {sel_cols} FROM {q_tbl} WHERE CAST({q_uid} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))",  # noqa: S608
            [uid_list],
        )
        src_key = su.canonical_source_name(src_alias, lower=True)
        rows = (
            rel.to_arrow_table().to_pylist() if hasattr(rel, "to_arrow_table") else rel.fetch_arrow_table().to_pylist()
        )
        for rec in rows:
            u_str = str(rec.get(actual_uid))
            by_src[(src_alias.lower(), u_str)] = rec
            by_src[(src_key, u_str)] = rec
            by_uid.setdefault(u_str, rec)
    return by_src, by_uid


def _lookup_record(
    by_src: Mapping[tuple[str, str], dict[str, Any]], by_uid: Mapping[str, dict[str, Any]], src: str, uid: str
) -> dict[str, Any] | None:
    s_low = src.strip().lower()
    s_can = su.canonical_source_name(s_low)
    return by_src.get((s_low, uid)) or by_src.get((s_can, uid)) or by_uid.get(uid)


def _finite_float_or_zero(val: Any) -> float:
    return (
        float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) else 0.0
    )


def _extract_batch_cleanlab_features(scored_rows: list[dict[str, Any]]) -> list[tuple[float, ...]]:
    gamma_cols = sorted({k for row in scored_rows for k in row if k.lower().startswith("gamma_")})
    if gamma_cols:
        return [tuple(_finite_float_or_zero(row.get(k)) for k in gamma_cols) for row in scored_rows]
    return [(_finite_float_or_zero(row.get("match_weight")),) for row in scored_rows]


def _remove_excluded_label_keys(
    con: Any,
    labels_tbl: str,
    cols: list[str],
    ul_col: str,
    ur_col: str,
    excluded_tuples: list[tuple[str, str, str, str]],
) -> None:
    excl_alias = f"_fuse_cl_excl_{uuid.uuid4().hex[:8]}"
    q_tbl = su.escape_identifier(labels_tbl)
    q_excl = su.escape_identifier(excl_alias)
    q_ul, q_ur = su.escape_identifier(ul_col), su.escape_identifier(ur_col)
    sel_cols = ", ".join(f"t.{su.escape_identifier(c)}" for c in cols)
    con.register(
        excl_alias,
        pa.table(
            {
                "_ul": [t[0] for t in excluded_tuples],
                "_sl": [t[1] for t in excluded_tuples],
                "_ur": [t[2] for t in excluded_tuples],
                "_sr": [t[3] for t in excluded_tuples],
            }
        ),
    )
    try:
        con.execute(
            f"CREATE OR REPLACE TABLE {q_tbl} AS "  # noqa: S608
            f"SELECT {sel_cols} FROM {q_tbl} AS t "
            f"WHERE NOT EXISTS ("
            f"SELECT 1 FROM {q_excl} AS e "
            f"WHERE COALESCE(CAST(t.{q_ul} AS VARCHAR), '') = e._ul "
            f"AND COALESCE(CAST(t.source_dataset_l AS VARCHAR), '') = e._sl "
            f"AND COALESCE(CAST(t.{q_ur} AS VARCHAR), '') = e._ur "
            f"AND COALESCE(CAST(t.source_dataset_r AS VARCHAR), '') = e._sr)"
        )
    finally:
        with contextlib.suppress(Exception):
            con.unregister(excl_alias)


def filter_suspected_mislabels_in_table(
    con: Any,
    labels_tbl: str,
    aligned_tables: Mapping[str, str],
    settings_dict: Mapping[str, Any],
    cfg: Mapping[str, Any],
    temp_dir: Path,
    *,
    seed: int = 42,
) -> int:
    """Identify and exclude Cleanlab suspected mislabels from `labels_tbl`, returning excluded count."""
    ul_col, ur_col, cols = _uid_col_from_labels(con, labels_tbl, settings_dict)
    q_tbl, q_ul, q_ur = su.escape_identifier(labels_tbl), su.escape_identifier(ul_col), su.escape_identifier(ur_col)
    raw_rows = con.execute(
        f"SELECT CAST({q_ul} AS VARCHAR), COALESCE(CAST(source_dataset_l AS VARCHAR), ''), "  # noqa: S608
        f"CAST({q_ur} AS VARCHAR), COALESCE(CAST(source_dataset_r AS VARCHAR), ''), "
        f"TRY_CAST(clerical_match_score AS DOUBLE) "
        f"FROM {q_tbl} "
        f"WHERE isfinite(TRY_CAST(clerical_match_score AS DOUBLE)) "
        f"AND TRY_CAST(clerical_match_score AS DOUBLE) >= 0.0 AND TRY_CAST(clerical_match_score AS DOUBLE) <= 1.0 "
        f"ORDER BY 1, 2, 3, 4"
    ).fetchall()
    if not raw_rows:
        return 0
    uids_needed = {str(r[0]) for r in raw_rows} | {str(r[2]) for r in raw_rows}
    uid_base = str(settings_dict.get("unique_id_column_name") or "unique_id")
    by_src, by_uid = _fetch_records_map(con, aligned_tables, uids_needed, uid_base)
    rec_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    matched_keys: list[tuple[str, str, str, str]] = []
    matched_labels: list[int] = []
    for ul, sl, ur, sr, score in raw_rows:
        rec_l = _lookup_record(by_src, by_uid, str(sl), str(ul))
        rec_r = _lookup_record(by_src, by_uid, str(sr), str(ur))
        if rec_l is None or rec_r is None:
            continue
        rec_pairs.append((rec_l, rec_r))
        matched_keys.append((str(ul), str(sl), str(ur), str(sr)))
        matched_labels.append(1 if float(score) >= CLERICAL_MATCH_THRESHOLD else 0)
    if not rec_pairs:
        return 0
    scored = score_pairs_wide(con, dict(settings_dict), temp_dir, rec_pairs, input_tables=aligned_tables, cfg=cfg)
    features = _extract_batch_cleanlab_features(scored)
    keep_mask, _ = detect_noisy_labels_confident_learning(features, matched_labels, seed=seed)
    excluded_tuples = [k for k, keep in zip(matched_keys, keep_mask, strict=True) if not keep]
    if not excluded_tuples:
        return 0
    if len(excluded_tuples) >= len(raw_rows):
        raise FuseProblemError(
            422,
            "Cleanlab suspected-mislabel exclusion filtered out all usable labels.",
            title="No Usable Labels After Cleanlab Filtering",
            code="CLEANLAB_NO_USABLE_LABELS",
            remediation="Inspect suspected mislabels or disable exclude_suspected_mislabels before retraining.",
        )
    _remove_excluded_label_keys(con, labels_tbl, cols, ul_col, ur_col, excluded_tuples)
    return len(excluded_tuples)
