"""Persisted Beta calibration parameter extraction and spillable DuckDB Parquet annotation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from fused_engine import sqlutil as su

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb

    from fused_engine.storage.models import ModelVersion


def extract_beta_calibration_params(mv: ModelVersion | None) -> tuple[float, float, float] | None:
    """Return finite (a, b, c) Beta calibration parameters from `mv.metrics_json`, or None."""
    if mv is None or not isinstance(mv.metrics_json, Mapping):
        return None
    bc = mv.metrics_json.get("beta_calibration")
    if not isinstance(bc, Mapping):
        return None
    vals: list[float] = []
    for key in ("a", "b", "c"):
        raw: Any = bc.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        fval = float(raw)
        if not math.isfinite(fval):
            return None
        vals.append(fval)
    return vals[0], vals[1], vals[2]


def _beta_probability_sql(col_map: Mapping[str, str], a: float, b: float, c: float) -> str:
    if (mp_col := col_map.get("match_probability")) is not None:
        raw_p = f"CAST({su.escape_identifier(mp_col)} AS DOUBLE)"
    elif (mw_col := col_map.get("match_weight")) is not None:
        q_mw = su.escape_identifier(mw_col)
        mw_c = f"CAST({q_mw} AS DOUBLE)"
        raw_p = (
            f"(CASE WHEN {q_mw} IS NOT NULL AND isfinite({mw_c}) "
            f"THEN 1.0 / (1.0 + POW(2.0, -LEAST(1000.0, GREATEST(-1000.0, {mw_c})))) "
            f"ELSE 0.5::DOUBLE END)"
        )
    else:
        raw_p = "0.5::DOUBLE"
    safe_p = f"(CASE WHEN {raw_p} IS NOT NULL AND isfinite({raw_p}) THEN {raw_p} ELSE 0.5::DOUBLE END)"
    p_clip = f"LEAST(1.0 - 1e-6, GREATEST(1e-6, {safe_p}))"
    logit = f"GREATEST(-500.0, LEAST(500.0, ({a!r}::DOUBLE * LN({p_clip})) - ({b!r}::DOUBLE * LN(1.0 - {p_clip})) + {c!r}::DOUBLE))"
    return f"(1.0 / (1.0 + EXP(-({logit})))) AS {su.escape_identifier('calibrated_probability')}"


def annotate_parquet_with_beta_calibration(
    con: duckdb.DuckDBPyConnection, pq_path: Path, params: tuple[float, float, float]
) -> None:
    """Stream-rewrite a scored Parquet file in DuckDB to add a `calibrated_probability` column."""
    if not pq_path.is_file() or not su.is_valid_parquet(pq_path):
        return
    cols = list(pq.read_schema(pq_path).names)
    if not cols:
        return
    col_map = {col.lower(): col for col in cols}
    keep_cols = [su.escape_identifier(col) for col in cols if col.lower() != "calibrated_probability"]
    cal_expr = _beta_probability_sql(col_map, *params)
    select_sql = f"SELECT {', '.join([*keep_cols, cal_expr])} FROM read_parquet({su.sql_str(pq_path)})"  # noqa: S608
    su.copy_parquet_atomic(con, select_sql, pq_path)
