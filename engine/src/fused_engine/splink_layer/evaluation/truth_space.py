"""Truth-space curve extraction, Davis-Goadrich PR-AUC, and threshold metric evaluation."""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any

from splink import DuckDBAPI

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.em import CLERICAL_MATCH_THRESHOLD
from fused_engine.splink_layer.em.probabilities import _is_finite_num
from fused_engine.sqlutil import drop_rel, escape_identifier

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import duckdb

type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection

SPLINK_BLOCKING_ANALYSIS_LOCK = _c.SPLINK_BLOCKING_ANALYSIS_LOCK
_EVAL_M = ["f1", "accuracy", "specificity", "npv"]


_VALID_CLERICAL_SQL = (
    "TRY_CAST(clerical_match_score AS DOUBLE) IS NOT NULL "
    "AND isfinite(TRY_CAST(clerical_match_score AS DOUBLE)) "
    "AND TRY_CAST(clerical_match_score AS DOUBLE) >= 0.0 "
    "AND TRY_CAST(clerical_match_score AS DOUBLE) <= 1.0"
)
_VALID_MW_SQL = "TRY_CAST(match_weight AS DOUBLE) IS NOT NULL AND isfinite(TRY_CAST(match_weight AS DOUBLE))"


def _normalize_truth_space_records(rows: list[_Rec]) -> list[_Rec]:
    out: list[_Rec] = []
    for r in rows:
        if "truth_threshold" not in r or r["truth_threshold"] is None:
            out.append(r)
        elif _is_finite_num(tt := r["truth_threshold"]):
            r["truth_threshold"] = round(float(tt), 6)
            out.append(r)
    return out


def _sanitize_truth_space_table(con: _Con) -> int:
    desc = con.execute("DESCRIBE __splink__labels_with_predictions").fetchall()
    cnames = {str(r[0]).lower() for r in desc}
    proj = ", ".join(escape_identifier(str(r[0])) for r in desc)
    if "found_by_blocking_rules" not in cnames:
        proj += ", TRUE AS found_by_blocking_rules"
    conds: list[str] = []
    if "clerical_match_score" in cnames:
        conds.append(_VALID_CLERICAL_SQL)
    if "match_weight" in cnames:
        conds.append(_VALID_MW_SQL)
    where_sql = f" WHERE {' AND '.join(conds)}" if conds else ""
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE __splink__labels_with_predictions AS SELECT {proj} FROM __splink__labels_with_predictions{where_sql}"  # noqa: S608
    )
    cnt = con.execute("SELECT COUNT(*) FROM __splink__labels_with_predictions").fetchone()
    return int(cnt[0]) if cnt else 0


def compute_splink_truth_space_from_scored(con: _Con, labels_with_predictions_sql: str, **kw: Any) -> list[_Rec]:
    api, sdf = DuckDBAPI(connection=getattr(con, "_raw", con)), None
    with SPLINK_BLOCKING_ANALYSIS_LOCK:
        con.execute(f"CREATE OR REPLACE TEMP TABLE __splink__labels_with_predictions AS {labels_with_predictions_sql}")
        try:
            if _sanitize_truth_space_table(con) == 0:
                return []
            pipe = _c.CTEPipeline()
            pipe.enqueue_list_of_sqls(
                _c.truth_space_sqls(
                    CLERICAL_MATCH_THRESHOLD, kw.get("match_weight_round_to_nearest", 0.1), kw.get("total_labels"), True
                )
            )
            sdf = api.sql_pipeline_to_splink_dataframe(pipe)
            return _normalize_truth_space_records(sdf.as_record_list())
        finally:
            _c.drop_sdfs(sdf)
            drop_rel(con, "__splink__labels_with_predictions")


def _clean_metric_float(v: float) -> float:
    return round(0.0 if not math.isfinite(v) else v, 6)


def _opt_finite(r: Mapping[str, Any], key: str, default: float = 0.0) -> float | None:
    if (raw := r.get(key)) is None:
        return default
    if isinstance(raw, bool):
        return None
    with contextlib.suppress(TypeError, ValueError):
        f = float(raw)
        return f if math.isfinite(f) else None
    return None


def _dg_segment_area(tp_a: float, fp_a: float, tp_b: float, fp_b: float, p_tot: float) -> float:
    """Davis-Goadrich (2006) / Boyd et al. (2013) analytical nonlinear PR-AUC segment integral."""
    dtp = tp_b - tp_a
    if dtp <= 0.0 or p_tot <= 0.0:
        return 0.0
    dfp = max(0.0, fp_b - fp_a)
    c = tp_a + fp_a
    if c <= 0.0:
        denom_b = tp_b + fp_b
        return (dtp / p_tot) * (tp_b / denom_b) if denom_b > 0.0 else 0.0
    slope1 = 1.0 + (dfp / dtp)
    integral = (dtp / slope1) + ((tp_a * slope1 - c) / (slope1 * slope1)) * math.log1p((slope1 * dtp) / c)
    return integral / p_tot


def _parse_pr_row(r: Mapping[str, Any]) -> tuple[float, float, float, float, float, bool] | None:
    rv = _opt_finite(r, "recall")
    if rv is None:
        return None
    has_raw_counts = r.get("tp") is not None or r.get("fp") is not None
    tp_opt, fp_opt = _opt_finite(r, "tp"), _opt_finite(r, "fp")
    has_counts = has_raw_counts and tp_opt is not None and fp_opt is not None and tp_opt >= 0.0 and fp_opt >= 0.0
    tp_b = tp_opt if has_counts and tp_opt is not None else 0.0
    fp_b = fp_opt if has_counts and fp_opt is not None else 0.0
    pv = (1.0 if (tp_b + fp_b) <= 0.0 else _opt_finite(r, "precision")) if has_counts else _opt_finite(r, "precision")
    if pv is None:
        return None
    p_raw = _opt_finite(r, "p")
    p_tot = p_raw if (p_raw is not None and p_raw > 0.0) else (tp_b / rv if (has_counts and rv > 0.0) else 0.0)
    return rv, pv, tp_b, fp_b, p_tot, has_counts


def compute_pr_auc(val: Sequence[_Rec]) -> float:
    """Compute tie-accurate PR-AUC via Davis-Goadrich nonlinear interpolation (step fallback if counts absent)."""
    pr_prev, tp_prev, fp_prev, raw_auc = 0.0, 0.0, 0.0, 0.0
    keyed = [
        (tt, r)
        for r in val
        if r.get("truth_threshold") is not None and (tt := _opt_finite(r, "truth_threshold")) is not None
    ]
    ordered = [r for _, r in sorted(keyed, key=lambda x: (x[0], -(_opt_finite(x[1], "recall") or -1.0)), reverse=True)]
    for r in ordered:
        if (parsed := _parse_pr_row(r)) is None:
            continue
        rv, pv, tp_b, fp_b, p_tot, has_counts = parsed
        if rv <= pr_prev:
            if has_counts and rv == pr_prev and tp_b == tp_prev and fp_b > fp_prev:
                fp_prev = fp_b
            continue
        if has_counts and tp_b > tp_prev and fp_b >= fp_prev and p_tot > 0.0:
            raw_auc += _dg_segment_area(tp_prev, fp_prev, tp_b, fp_b, p_tot)
            tp_prev, fp_prev = tp_b, fp_b
        else:
            raw_auc += (rv - pr_prev) * pv
        pr_prev = rv
    if not math.isfinite(raw_auc):
        return 0.0
    return round(max(0.0, min(1.0, raw_auc)), 6)


_compute_pr_auc = compute_pr_auc


def extract_truth_space_metrics_at_threshold(
    recs: list[_Rec], threshold_weight: float | None = 0.0
) -> dict[str, float]:
    ftw = float(threshold_weight) if threshold_weight is not None else 0.0
    ks = ("precision", "recall", "f1", "f0_5", "f2", "mcc", "pr_auc", "max_f1", "optimal_threshold_weight")
    zero = dict(zip(ks, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ftw), strict=True))
    if not recs:
        return zero
    val = [r for r in recs if r.get("truth_threshold") is not None and _opt_finite(r, "truth_threshold") is not None]
    if not val:
        return zero
    auc = compute_pr_auc(val)
    bf1 = max(
        val,
        key=lambda r: (
            _clean_metric_float(float(r.get("f1") or 0.0)),
            _clean_metric_float(float(r.get("accuracy") or 0.0)),
            float(r["truth_threshold"]),
        ),
    )
    mf1 = _clean_metric_float(float(bf1.get("f1") or 0.0))
    otw = round(float(bf1["truth_threshold"]), 4)
    if threshold_weight is None:
        row = bf1
    else:
        qual = [r for r in val if float(r["truth_threshold"]) >= ftw - 1e-6]
        if not qual:
            return {**zero, "pr_auc": auc, "max_f1": mf1, "optimal_threshold_weight": otw}
        row = min(qual, key=lambda r: float(r["truth_threshold"]))
    if float(row.get("p") or 0.0) <= 0.0:
        return {**zero, "pr_auc": auc, "max_f1": mf1, "optimal_threshold_weight": otw}
    denom = float(row.get("tp") or 0.0) + float(row.get("fp") or 0.0)
    pr = float(row.get("precision") or 0.0) if denom > 0.0 else 0.0
    vals = (
        _clean_metric_float(pr),
        _clean_metric_float(float(row.get("recall") or 0.0)),
        _clean_metric_float(float(row.get("f1") or 0.0)),
        _clean_metric_float(float(row.get("f0_5") or 0.0)),
        _clean_metric_float(float(row.get("f2") or 0.0)),
        _clean_metric_float(float(row.get("phi") or 0.0)),
        auc,
        mf1,
        otw,
    )
    return dict(zip(ks, vals, strict=True))
