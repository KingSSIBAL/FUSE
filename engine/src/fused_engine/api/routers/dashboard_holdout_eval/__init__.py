"""Unfloored Linker scoring, Horvitz-Thompson holdout evaluation, and clerical KPI helpers."""

from __future__ import annotations

import contextlib
import math
import uuid
from typing import TYPE_CHECKING, Any, TypeGuard

import duckdb
import pyarrow as pa
from fastapi import status

from fused_engine.api.deps import prob
from fused_engine.api.routers.dashboard_holdout_context import (
    _HOLDOUT_CACHE_LOCK,
    _HOLDOUT_SCORED_CACHE,
    _UNSURE_SCORE_SENTINEL,
    HoldoutEvalContext,
    logger,
)
from fused_engine.api.routers.dashboard_holdout_eval.clerical import (
    compute_metrics_from_sqlite_labels as compute_metrics_from_sqlite_labels,
)
from fused_engine.api.routers.dashboard_holdout_eval.clerical import evaluate_clerical_kpis as evaluate_clerical_kpis
from fused_engine.api.routers.dashboard_holdout_eval.clerical import (
    score_clerical_labels_unfloored as score_clerical_labels_unfloored,
)
from fused_engine.api.routers.dashboard_holdout_eval.clerical import (
    sqlite_labels_predictions_sql as sqlite_labels_predictions_sql,
)
from fused_engine.api.routers.dashboard_holdout_eval.clerical import (
    truth_space_from_scored_rows as truth_space_from_scored_rows,
)
from fused_engine.api.routers.dashboard_holdout_eval.linker_scoring import (
    _build_scored_labels_join_sql,
    _holdout_cache_key,
    _holdout_linker_and_labels,
    _lookup_holdout_band,
)
from fused_engine.api.routers.dashboard_stats import attach_holdout_intervals
from fused_engine.review import estimate_active_inference_metrics_duckdb
from fused_engine.schemas import BenchmarkErrorPair
from fused_engine.splink_layer.training import (
    compute_horvitz_thompson_truth_space_from_scored,
    extract_truth_space_metrics_at_threshold,
    score_holdout_labels_with_linker,
)
from fused_engine.sqlutil import (
    canonical_source_name,
    escape_identifier,
    match_probability_sql,
    match_weight_to_probability,
    preferred_uid_from_cfg,
    reconcile_link_type,
    resolve_input_tables,
)
from fused_engine.storage.store import find_scored_source_for_con

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore


def _is_finite_real(val: object) -> TypeGuard[int | float]:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def compute_kish_effective_n(holdout_ctx: HoldoutEvalContext | None, single_src: str | None = None) -> float | None:
    if holdout_ctx is None or not holdout_ctx.rows:
        return None
    if not holdout_ctx.band_populations:
        return float(len(holdout_ctx.rows))
    if not holdout_ctx.pair_band_ci:
        return None
    band_n: dict[int, int] = {}
    for uid_l, uid_r, _, src_l, src_r in holdout_ctx.rows:
        b = _lookup_holdout_band(holdout_ctx.pair_band_ci, src_l, uid_l, src_r, uid_r, single_src)
        if b < 0 or b >= len(holdout_ctx.band_populations):
            return None
        band_n[b] = band_n.get(b, 0) + 1
    sum_w = 0.0
    sum_w2 = 0.0
    for b, n_h in band_n.items():
        n_pop = float(holdout_ctx.band_populations[b])
        if n_pop <= 0.0 or n_h > n_pop + 1e-9:
            return None
        w = n_pop / float(n_h)
        sum_w += n_h * w
        sum_w2 += n_h * w * w
    return round((sum_w * sum_w) / sum_w2, 2) if sum_w2 > 0 else float(len(holdout_ctx.rows))


def _canon_error_pair(u_l: Any, u_r: Any, s_l: Any, s_r: Any, mw: Any, *, is_fn: bool) -> BenchmarkErrorPair:
    sl_val = str(s_l or "").strip() or "default"
    sr_val = str(s_r or "").strip() or "default"
    ul_str, ur_str = str(u_l), str(u_r)
    is_canon = (sl_val, ul_str) <= (sr_val, ur_str)
    return BenchmarkErrorPair(
        left_id=ul_str if is_canon else ur_str,
        right_id=ur_str if is_canon else ul_str,
        src_l=sl_val if is_canon else sr_val,
        src_r=sr_val if is_canon else sl_val,
        error_type="false_negative" if is_fn else "false_positive",
        match_weight=round(float(mw), 4),
        ground_truth=is_fn,
    )


def _err_row_sort_key(row: Mapping[str, Any], threshold_w: float) -> tuple[float, str, str, str, str]:
    ul = row.get("uid_l") if row.get("uid_l") is not None else row.get("unique_id_l", "")
    ur = row.get("uid_r") if row.get("uid_r") is not None else row.get("unique_id_r", "")
    sl = str(row.get("src_l") or row.get("source_dataset_l") or "")
    sr = str(row.get("src_r") or row.get("source_dataset_r") or "")
    return (abs(float(row.get("match_weight") or 0.0) - threshold_w), str(ul), str(ur), sl, sr)


def _format_holdout_error_pairs(
    err_rows: Sequence[Mapping[str, Any]], threshold_w: float
) -> tuple[list[BenchmarkErrorPair], int]:
    ranked = sorted(err_rows, key=lambda r: _err_row_sort_key(r, threshold_w))
    pairs = [
        _canon_error_pair(
            row.get("uid_l") if row.get("uid_l") is not None else row.get("unique_id_l", ""),
            row.get("uid_r") if row.get("uid_r") is not None else row.get("unique_id_r", ""),
            row.get("src_l") or row.get("source_dataset_l") or "",
            row.get("src_r") or row.get("source_dataset_r") or "",
            row.get("match_weight") or 0.0,
            is_fn=str(row.get("truth_status") or "").upper() == "FN",
        )
        for row in ranked[:100]
    ]
    return pairs, len(ranked)


def _extract_error_rows_from_scored(
    scored_rows: Sequence[Mapping[str, Any]], threshold_w: float
) -> list[dict[str, Any]]:
    tw = float(threshold_w)
    out: list[dict[str, Any]] = []
    for r in scored_rows:
        cms = float(r.get("clerical_match_score") or 0.0)
        fb = bool(r.get("found_by_blocking_rules", True))
        mw = float(r.get("match_weight") or 0.0)
        if cms < 0.5 and fb and mw >= tw:
            out.append({**r, "match_weight": mw, "truth_status": "FP"})
        elif cms >= 0.5 and (not fb or mw < tw):
            out.append({**r, "match_weight": mw if fb else -999.0, "truth_status": "FN"})
    return out


def _expected_unsure_by_band(holdout_ctx: HoldoutEvalContext, single_src: str | None) -> dict[int, int]:
    out: dict[int, int] = {}
    for u_l, u_r, s_l, s_r in holdout_ctx.unsure_rows:
        b = _lookup_holdout_band(holdout_ctx.pair_band_ci, s_l, u_l, s_r, u_r, single_src)
        bk = b if b >= 0 else 0
        out[bk] = out.get(bk, 0) + 1
    return out


def _scored_prob_query(con: DuckCon, scored_src: str) -> str | None:
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    desc_q = f"DESCRIBE {escape_identifier(scored_src.strip(chr(34)))}" if is_tbl else f"DESCRIBE FROM {scored_src}"
    cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(desc_q).fetchall()}
    return match_probability_sql(scored_src, cols)


def _parse_oasis_decided_rows(
    decided_rows: Sequence[Mapping[str, Any]], band_populations: Sequence[float]
) -> tuple[list[tuple[int, float, float]], dict[int, int], dict[int, float], float, bool]:
    band_n: dict[int, int] = {}
    parsed: list[tuple[int, float, float]] = []
    for r in decided_rows:
        sc = r.get("clerical_match_score")
        mw = r.get("match_weight")
        if not _is_finite_real(sc) or not _is_finite_real(mw):
            continue
        sc_f = float(sc)
        if sc_f < 0.0 or sc_f > 1.0:
            continue
        b = int(r.get("band_id", 0))
        band_n[b] = band_n.get(b, 0) + 1
        p = match_weight_to_probability(float(mw)) if bool(r.get("found_by_blocking_rules", True)) else 0.0
        y = 1.0 if sc_f >= 0.5 else 0.0
        parsed.append((b, p, y))
    has_pops = any(float(v) > 0.0 for v in band_populations)
    band_pop_map = {
        b: (
            float(band_populations[b])
            if 0 <= b < len(band_populations) and float(band_populations[b]) > 0.0
            else float(n_h)
        )
        for b, n_h in band_n.items()
    }
    total_pop = sum(float(v) for v in band_populations if float(v) > 0.0) if has_pops else float(len(parsed))
    return parsed, band_n, band_pop_map, total_pop, has_pops


def _oasis_prob_stats(con: DuckCon, prob_sql: str) -> tuple[int, float, float, float] | None:
    with contextlib.suppress(Exception):
        row = con.execute(
            f"SELECT COUNT(*)::BIGINT, MIN(p), MAX(p), AVG(p) FROM ("  # noqa: S608
            f"SELECT LEAST(1.0, GREATEST(0.0, CAST(match_probability AS DOUBLE))) AS p FROM ({prob_sql}) AS _src "
            f"WHERE match_probability IS NOT NULL AND isfinite(CAST(match_probability AS DOUBLE)))"
        ).fetchone()
        if row and row[0] and int(row[0]) > 0:
            return int(row[0]), float(row[1]), float(row[2]), float(row[3])
    return None


def _resolve_oasis_covered_bands(
    con: DuckCon, scored_src: str | None, band_populations: Sequence[float], has_pops: bool
) -> tuple[str | None, set[int], tuple[int, float, float, float] | None]:
    if not scored_src or not has_pops:
        return None, set(), None
    prob_sql: str | None = None
    with contextlib.suppress(Exception):
        prob_sql = _scored_prob_query(con, scored_src)
    if prob_sql is None:
        return None, set(), None
    stats = _oasis_prob_stats(con, prob_sql)
    if stats is None:
        return None, set(), None
    n_scored = stats[0]
    pos_bands = [b for b, v in enumerate(band_populations) if float(v) > 0.0]
    for start in range(len(pos_bands)):
        suffix = pos_bands[start:]
        if round(sum(float(band_populations[b]) for b in suffix)) == n_scored:
            return prob_sql, set(suffix), stats
    return None, set(), None


def _oasis_cov_probs_consistent(
    cov_rows: Sequence[tuple[int, float, float]],
    covered_bands: set[int],
    band_n: Mapping[int, int],
    band_pop_map: Mapping[int, float],
    stats: tuple[int, float, float, float],
) -> bool:
    n_scored, min_p, max_p, avg_p = stats
    if any(band_n.get(b, 0) <= 0 or band_n[b] > band_pop_map[b] + 1e-9 for b in covered_bands):
        return False
    if any(p < min_p - 1e-4 or p > max_p + 1e-4 for _, p, _ in cov_rows):
        return False
    by_band: dict[int, list[float]] = {}
    for b, p, _ in cov_rows:
        by_band.setdefault(b, []).append(p)
    ht_sum = 0.0
    var_sum = 0.0
    for b, ps in by_band.items():
        n_h = len(ps)
        n_pop = band_pop_map[b]
        mean_b = sum(ps) / n_h
        ht_sum += n_pop * mean_b
        if n_pop > n_h and n_h > 1:
            s2 = sum((x - mean_b) ** 2 for x in ps) / (n_h - 1)
            var_sum += (n_pop * n_pop) * (1.0 - n_h / n_pop) * (s2 / n_h)
    ht_mean = ht_sum / float(n_scored)
    se_mean = math.sqrt(var_sum) / float(n_scored) if var_sum > 0.0 else 0.0
    tol = max(1e-4, 4.0 * se_mean)
    return abs(ht_mean - avg_p) <= tol


def _pure_ht_band_totals(
    rows: Sequence[tuple[int, float, float]], band_n: Mapping[int, int], band_pop_map: Mapping[int, float], thr_p: float
) -> tuple[float, float, float, float]:
    tp = fp = fn = total_matches = 0.0
    for b, p, y in rows:
        n_h = band_n[b]
        w = max(band_pop_map[b], float(n_h)) / float(n_h)
        total_matches += w * y
        if p >= thr_p:
            tp += w * y
            fp += w * (1.0 - y)
        else:
            fn += w * y
    return tp, fp, fn, total_matches


def compute_oasis_holdout_metrics(
    con: DuckCon,
    decided_rows: Sequence[Mapping[str, Any]],
    band_populations: Sequence[float],
    threshold_w: float,
    *,
    scored_src: str | None = None,
) -> dict[str, float]:
    """Compute OASIS active-inference metrics for holdout evaluation via DuckDB streaming."""
    if not decided_rows or not _is_finite_real(threshold_w):
        return {}
    thr_p = match_weight_to_probability(float(threshold_w))
    parsed, band_n, band_pop_map, total_pop, has_pops = _parse_oasis_decided_rows(decided_rows, band_populations)
    if not parsed:
        return {
            "oasis_precision": 0.0,
            "oasis_recall": 0.0,
            "oasis_f1": 0.0,
            "oasis_tp": 0.0,
            "oasis_fp": 0.0,
            "oasis_fn": 0.0,
            "oasis_total_matches": 0.0,
            "oasis_sample_size": 0.0,
            "oasis_population_size": total_pop,
        }
    prob_sql, covered_bands, stats = _resolve_oasis_covered_bands(con, scored_src, band_populations, has_pops)
    cov_rows = [(b, p, y) for b, p, y in parsed if b in covered_bands] if covered_bands else []
    use_oasis = (
        prob_sql is not None
        and stats is not None
        and bool(covered_bands)
        and bool(cov_rows)
        and _oasis_cov_probs_consistent(cov_rows, covered_bands, band_n, band_pop_map, stats)
    )
    if not use_oasis:
        covered_bands = set()
    tp = fp = fn = total_matches = 0.0
    if use_oasis and prob_sql is not None:
        n_cov = len(cov_rows)
        cov_samples = [
            (p, y, min(1.0, band_n[b] / max(band_pop_map[b], float(band_n[b]))) / n_cov) for b, p, y in cov_rows
        ]
        cov_res = estimate_active_inference_metrics_duckdb(con, prob_sql, cov_samples, threshold_p=thr_p)
        tp += cov_res["tp"]
        fp += cov_res["fp"]
        fn += cov_res["fn"]
        total_matches += cov_res["total_matches"]
    uncov_rows = [(b, p, y) for b, p, y in parsed if b not in covered_bands]
    if uncov_rows:
        u_tp, u_fp, u_fn, u_tot = _pure_ht_band_totals(uncov_rows, band_n, band_pop_map, thr_p)
        tp += u_tp
        fp += u_fp
        fn += u_fn
        total_matches += u_tot
    tp_c, fp_c, fn_c = max(0.0, tp), max(0.0, fp), max(0.0, fn)
    precision = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0.0 else 0.0
    recall = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0.0 else 0.0
    f1_den = 2.0 * tp_c + fp_c + fn_c
    f1 = (2.0 * tp_c / f1_den) if f1_den > 0.0 else 0.0
    return {
        "oasis_precision": precision,
        "oasis_recall": recall,
        "oasis_f1": f1,
        "oasis_tp": tp_c,
        "oasis_fp": fp_c,
        "oasis_fn": fn_c,
        "oasis_total_matches": max(0.0, total_matches),
        "oasis_sample_size": float(len(parsed)),
        "oasis_population_size": total_pop,
    }


def _eval_from_scored_holdout_rows(
    con: DuckCon,
    scored_rows: Sequence[Mapping[str, Any]],
    band_populations: Sequence[float],
    threshold_w: float,
    include_errors: bool,
    *,
    n_unsure: int = 0,
    expected_unsure_by_band: Mapping[int, int] | None = None,
    stratified_bands: bool = True,
    scored_src: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float], list[BenchmarkErrorPair], int]:
    decided_rows = [
        r
        for r in scored_rows
        if _is_finite_real(r.get("clerical_match_score"))
        and 0.0 <= float(r["clerical_match_score"]) <= 1.0
        and _is_finite_real(r.get("match_weight"))
    ]
    unsure_rows = [
        r
        for r in scored_rows
        if r.get("clerical_match_score") is None
        or (_is_finite_real(r.get("clerical_match_score")) and float(r["clerical_match_score"]) < 0.0)
    ]
    if not decided_rows:
        return [], extract_truth_space_metrics_at_threshold([], threshold_weight=threshold_w), [], 0
    tbl_alias = f"_fuse_ho_sc_{uuid.uuid4().hex[:8]}"
    schema = pa.schema(
        [
            ("clerical_match_score", pa.float64()),
            ("found_by_blocking_rules", pa.bool_()),
            ("match_weight", pa.float64()),
            ("band_id", pa.int32()),
        ]
    )
    con.register(
        tbl_alias, pa.Table.from_pylist([{k: r[k] for k in schema.names} for r in decided_rows], schema=schema)
    )
    try:
        q_sc = escape_identifier(tbl_alias)
        recs = compute_horvitz_thompson_truth_space_from_scored(
            con,
            f"SELECT clerical_match_score, found_by_blocking_rules, match_weight, band_id FROM {q_sc}",  # noqa: S608
            band_populations,
        )
        metrics = extract_truth_space_metrics_at_threshold(recs, threshold_weight=threshold_w)
        attach_holdout_intervals(
            metrics,
            decided_rows,
            unsure_rows,
            band_populations,
            threshold_w,
            has_recs=bool(recs),
            n_unsure=n_unsure,
            expected_unsure_by_band=expected_unsure_by_band,
            stratified_bands=stratified_bands,
        )
        with contextlib.suppress(Exception):
            metrics.update(
                compute_oasis_holdout_metrics(con, decided_rows, band_populations, threshold_w, scored_src=scored_src)
            )
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tbl_alias)
    if not include_errors or not recs:
        return recs, metrics, [], 0
    err_pairs, err_total = _format_holdout_error_pairs(
        _extract_error_rows_from_scored(decided_rows, threshold_w), threshold_w
    )
    return recs, metrics, err_pairs, err_total


def is_holdout_band_error(exc: ValueError) -> bool:
    msg = str(exc)
    return "HOLDOUT_INVALID_BANDS" in msg or (
        "holdout" in msg.lower() and ("band_id" in msg or "non-positive population" in msg)
    )


def raise_known_truth_error(exc: ValueError) -> None:
    msg = str(exc)
    if "TRUTH_CLUSTER_EXPLOSION" in msg:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "TRUTH_CLUSTER_EXPLOSION",
            msg,
            "Sanitize placeholder values or choose a higher-cardinality ground-truth entity column.",
        ) from exc
    if "BCUBED_INVALID_UIDS" in msg:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "BCUBED_INVALID_UIDS",
            msg,
            "Ensure unique_id values are non-null and unique across clustered and ground-truth tables.",
        ) from exc
    if is_holdout_band_error(exc):
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "HOLDOUT_INVALID_BANDS",
            msg,
            "Re-sample the stratified holdout round so every decided pair carries its original sampling stratum (band_id) and positive stratum population (N_h).",
        ) from exc


def _rethrow_if_holdout_band_error(exc: Exception) -> None:
    if isinstance(exc, ValueError) and is_holdout_band_error(exc):
        raise exc


def _resolve_scored_holdout_bands(holdout_ctx: HoldoutEvalContext, single_src: str | None) -> tuple[list[int], bool]:
    all_pairs = [
        *holdout_ctx.rows,
        *((u_l, u_r, _UNSURE_SCORE_SENTINEL, s_l, s_r) for u_l, u_r, s_l, s_r in holdout_ctx.unsure_rows),
    ]
    bands = [_lookup_holdout_band(holdout_ctx.pair_band_ci, r[3], r[0], r[4], r[1], single_src) for r in all_pairs]
    strict_bands = bool(holdout_ctx.band_populations) or any(b >= 0 for b in bands)
    if strict_bands and any(b < 0 for b in bands):
        raise ValueError(
            "HOLDOUT_INVALID_BANDS: Holdout labels contain missing or negative band_id while band metadata is present; refusing to re-bin by current match_weight."
        )
    return bands, strict_bands


def _find_holdout_scored_src(con: DuckCon, store: ProjectStore, mv: ModelVersion | None) -> str | None:
    mv_ver = mv.version if mv is not None else None
    return find_scored_source_for_con(con, store, mv_ver, fallback_any=mv_ver is None, include_pool=True)


def _find_oasis_scored_src(con: DuckCon, store: ProjectStore, mv: ModelVersion | None) -> str | None:
    mv_ver = mv.version if mv is not None else None
    return find_scored_source_for_con(con, store, mv_ver, fallback_any=mv_ver is None, include_pool=False)


def _evaluate_holdout_via_scored(
    con: DuckCon,
    store: ProjectStore,
    mv: ModelVersion | None,
    cfg: Mapping[str, Any],
    holdout_ctx: HoldoutEvalContext,
    single_src: str | None,
    threshold_w: float,
    include_errors: bool,
) -> tuple[list[dict[str, Any]], dict[str, float], list[BenchmarkErrorPair], int]:
    bands, strict_bands = _resolve_scored_holdout_bands(holdout_ctx, single_src)
    scored_src = _find_holdout_scored_src(con, store, mv)
    if scored_src is None:
        return [], extract_truth_space_metrics_at_threshold([], threshold_weight=threshold_w), [], 0
    all_pairs = [
        *holdout_ctx.rows,
        *((u_l, u_r, _UNSURE_SCORE_SENTINEL, s_l, s_r) for u_l, u_r, s_l, s_r in holdout_ctx.unsure_rows),
    ]
    tbl_alias = f"_fuse_ho_fb_{uuid.uuid4().hex[:8]}"
    con.register(
        tbl_alias,
        pa.table(
            {
                "_lbl_id": list(range(len(all_pairs))),
                "uid_l": [r[0] for r in all_pairs],
                "uid_r": [r[1] for r in all_pairs],
                "clerical_match_score": [r[2] for r in all_pairs],
                "src_l": [r[3] for r in all_pairs],
                "src_r": [r[4] for r in all_pairs],
                "band_id": bands,
            }
        ),
    )
    try:
        base_sql = _build_scored_labels_join_sql(
            con,
            scored_src,
            escape_identifier(tbl_alias),
            preferred_uid_from_cfg(cfg),
            include_band=True,
            cutpoints=holdout_ctx.cutpoints,
            strict_bands=strict_bands,
        )
        scored_rows = con.sql(base_sql).to_arrow_table().to_pylist()
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tbl_alias)
    exp_uns = _expected_unsure_by_band(holdout_ctx, single_src)
    strat_bands = bool(holdout_ctx.band_populations) and bool(holdout_ctx.pair_band_ci)
    oasis_scored_src = _find_oasis_scored_src(con, store, mv)
    return _eval_from_scored_holdout_rows(
        con,
        scored_rows,
        holdout_ctx.band_populations,
        threshold_w,
        include_errors,
        n_unsure=holdout_ctx.n_unsure,
        expected_unsure_by_band=exp_uns,
        stratified_bands=strat_bands,
        scored_src=oasis_scored_src,
    )


def compute_holdout_evaluation(
    con: DuckCon,
    store: ProjectStore,
    mv: ModelVersion | None,
    cfg: Mapping[str, Any],
    holdout_ctx: HoldoutEvalContext,
    *,
    threshold_w: float = 0.0,
    include_errors: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, float], list[BenchmarkErrorPair], int]:
    if not holdout_ctx.rows:
        return [], extract_truth_space_metrics_at_threshold([], threshold_weight=threshold_w), [], 0
    input_tables = resolve_input_tables(con, dict(cfg))
    single_src = canonical_source_name(next(iter(input_tables)), lower=True) if len(input_tables) == 1 else None
    exp_uns = _expected_unsure_by_band(holdout_ctx, single_src)
    strat_bands = bool(holdout_ctx.band_populations) and bool(holdout_ctx.pair_band_ci)
    clean_settings = (
        {k: v for k, v in (mv.settings_json or {}).items() if not str(k).startswith("__fuse_")}
        if mv is not None
        else {}
    )
    if clean_settings and input_tables:
        eff_lt = reconcile_link_type(clean_settings, cfg, len(input_tables))
        active_bhash = str(cfg.get("active_blocking_hash") or "").strip()
        ckey = _holdout_cache_key(
            store, mv, clean_settings, input_tables, eff_lt, holdout_ctx, active_bhash=active_bhash
        )
        scored_src = _find_oasis_scored_src(con, store, mv)
        with _HOLDOUT_CACHE_LOCK:
            cached_rows = _HOLDOUT_SCORED_CACHE.get(ckey)
        if cached_rows is not None:
            return _eval_from_scored_holdout_rows(
                con,
                cached_rows,
                holdout_ctx.band_populations,
                threshold_w,
                include_errors,
                n_unsure=holdout_ctx.n_unsure,
                expected_unsure_by_band=exp_uns,
                stratified_bands=strat_bands,
                scored_src=scored_src,
            )
        try:
            with _holdout_linker_and_labels(con, store, clean_settings, cfg, input_tables, holdout_ctx, single_src) as (
                linker,
                lbl_tbl,
            ):
                scored_rows = score_holdout_labels_with_linker(
                    linker,
                    lbl_tbl,
                    cutpoints=holdout_ctx.cutpoints,
                    require_bands=bool(holdout_ctx.band_populations),
                    include_unsure=True,
                )
            with _HOLDOUT_CACHE_LOCK:
                if len(_HOLDOUT_SCORED_CACHE) >= 16:
                    _HOLDOUT_SCORED_CACHE.pop(next(iter(_HOLDOUT_SCORED_CACHE)))
                _HOLDOUT_SCORED_CACHE[ckey] = scored_rows
            return _eval_from_scored_holdout_rows(
                con,
                scored_rows,
                holdout_ctx.band_populations,
                threshold_w,
                include_errors,
                n_unsure=holdout_ctx.n_unsure,
                expected_unsure_by_band=exp_uns,
                stratified_bands=strat_bands,
                scored_src=scored_src,
            )
        except (KeyboardInterrupt, SystemExit, duckdb.InterruptException):
            raise
        except Exception as e:
            _rethrow_if_holdout_band_error(e)
            logger.warning("Unfloored Linker holdout evaluation failed; falling back to scored pairs.", exc_info=True)
    return _evaluate_holdout_via_scored(con, store, mv, cfg, holdout_ctx, single_src, threshold_w, include_errors)
