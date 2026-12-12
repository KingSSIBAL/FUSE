"""Scored-label feature loading, reliability bins, Beta calibration, and LTT zone statistics."""

from __future__ import annotations

import contextlib
import math
import random
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from fastapi import status
from sqlalchemy import text

from fused_engine.api.deps import find_scored_source, get_model_version, prob
from fused_engine.api.routers.review_common import known_sources_from_cfg, strip_src_norm_ci
from fused_engine.review import apply_beta_calibration
from fused_engine.review.calibration import fit_asymmetric_beta_calibration
from fused_engine.schemas import CalibrationReliabilityBin
from fused_engine.sqlutil import (
    escape_identifier,
    match_probability_sql,
    match_weight_to_probability,
    preferred_uid_from_cfg,
    resolve_link_type,
    resolve_pair_id_col,
)
from fused_engine.storage.models import LabelSet, ModelVersion

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.store import ProjectStore

_INT_SQL_TYPES = frozenset(
    {
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UBIGINT",
        "INT",
        "INT4",
        "INT8",
    }
)


_ACTIVE_QUEUE_SOURCES = frozenset({"uncertain", "suspicious", "bridge"})


@dataclass(frozen=True, slots=True)
class _LabeledScoredPair:
    uid_l: str
    src_l: str
    uid_r: str
    src_r: str
    clerical_match_score: float
    binary_label: int
    predicted_probability: float
    features: tuple[float, ...]
    label_set_id: str | None
    round_id: str | None
    queue_source: str = "manual"

    @property
    def pair_key(self) -> str:
        return f"{self.src_l}:{self.uid_l}:{self.src_r}:{self.uid_r}"


def _cast_scored_uid(expr: str, col_type: str) -> str:
    return f"TRY_CAST({expr} AS {col_type})" if col_type in _INT_SQL_TYPES else expr


def _scored_src_match_clause(has_src: bool) -> str:
    if not has_src:
        return ""
    ns = "LOWER(regexp_replace(TRIM({s}), '^(src_|norm_)', '', 'i'))"
    nl = "LOWER(regexp_replace(TRIM({l}), '^(src_|norm_)', '', 'i'))"
    eq = f"({ns} IN ('', 'default') OR {nl} IN ('', 'default') OR {ns} = {nl})"
    s_l = "COALESCE(CAST(s.source_dataset_l AS VARCHAR), '')"
    s_r = "COALESCE(CAST(s.source_dataset_r AS VARCHAR), '')"
    return f" AND {eq.format(s=s_l, l='e.src_l')} AND {eq.format(s=s_r, l='e.src_r')}"


def _to_prob_and_weight(raw_prob: object, raw_weight: object) -> tuple[float, float]:
    prob_v = float(raw_prob) if isinstance(raw_prob, (int, float)) and math.isfinite(float(raw_prob)) else None
    mw_v = float(raw_weight) if isinstance(raw_weight, (int, float)) and math.isfinite(float(raw_weight)) else None
    if prob_v is None and mw_v is not None:
        prob_v = match_weight_to_probability(mw_v, clamp=60.0)
    p_clean = min(1.0 - 1e-6, max(1e-6, 0.5 if prob_v is None else prob_v))
    w_clean = mw_v if mw_v is not None else math.log2(p_clean / (1.0 - p_clean))
    return p_clean, w_clean


def _infer_single_label_src(cfg: Mapping[str, Any] | None, raw_rows: Sequence[Any]) -> str | None:
    if cfg is not None:
        srcs = known_sources_from_cfg(dict(cfg))
        if len(srcs) == 1 and resolve_link_type(dict(cfg), 1) == "dedupe_only":
            return strip_src_norm_ci(next(iter(srcs))) or None
    non_def = {
        s for r in raw_rows for raw_s in (r[1], r[3]) if (s := strip_src_norm_ci(str(raw_s or ""))) and s != "default"
    }
    return next(iter(non_def)) if len(non_def) == 1 else None


def _canon_label_dedup_key(
    uid_l: str, src_l: str, uid_r: str, src_r: str, single_src: str | None
) -> tuple[str, str, str, str]:
    sl = strip_src_norm_ci(src_l)
    sr = strip_src_norm_ci(src_r)
    fb = single_src or "default"
    sl = fb if sl in ("", "default") else sl
    sr = fb if sr in ("", "default") else sr
    return (sl, uid_l, sr, uid_r) if (sl, uid_l) <= (sr, uid_r) else (sr, uid_r, sl, uid_l)


def _query_non_holdout_label_rows(session: Session, label_set_id: str | None) -> list[Any]:
    if label_set_id:
        ls = session.get(LabelSet, label_set_id)
        if ls is not None and ls.kind == "holdout":
            raise prob(
                status.HTTP_409_CONFLICT,
                "HOLDOUT_QUARANTINE_FORBIDDEN",
                "Holdout evaluation label sets cannot be used for calibration, LTT certification, or label-noise analysis.",
                "Select a non-holdout ('human' or 'imported') label set or omit label_set_id.",
            )
        sql = (
            "SELECT lc.uid_l, lc.src_l, lc.uid_r, lc.src_r, lc.clerical_match_score, lc.label_set_id, lc.round_id, lc.created_at, lc.id, lc.queue_source "
            "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
            "WHERE ls.kind != 'holdout' AND lc.label_set_id = :lsid "
            "ORDER BY lc.created_at DESC, lc.id DESC"
        )
        return list(session.execute(text(sql), {"lsid": label_set_id}).all())
    sql = (
        "SELECT lc.uid_l, lc.src_l, lc.uid_r, lc.src_r, lc.clerical_match_score, lc.label_set_id, lc.round_id, lc.created_at, lc.id, lc.queue_source "
        "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
        "WHERE ls.kind != 'holdout' "
        "ORDER BY CASE WHEN ls.kind = 'imported' THEN 1 ELSE 0 END ASC, lc.created_at DESC, lc.id DESC"
    )
    return list(session.execute(text(sql)).all())


def _valid_decided_score(raw_score: object) -> float | None:
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        return None
    val = float(raw_score)
    return val if (math.isfinite(val) and 0.0 <= val <= 1.0) else None


def _fetch_decided_labels(
    session: Session, label_set_id: str | None, *, cfg: Mapping[str, Any] | None = None
) -> list[tuple[str, str, str, str, float, str | None, str | None, str]]:
    raw_rows = _query_non_holdout_label_rows(session, label_set_id)
    if not raw_rows:
        return []
    single_src = _infer_single_label_src(cfg, raw_rows)
    seen: set[tuple[str, str, str, str]] = set()
    kept: list[tuple[str, str, tuple[str, str, str, str, float, str | None, str | None, str]]] = []
    for r in raw_rows:
        ul, sl, ur, sr = str(r[0]), str(r[1] or "default"), str(r[2]), str(r[3] or "default")
        key = _canon_label_dedup_key(ul, sl, ur, sr, single_src)
        if key in seen:
            continue
        seen.add(key)
        if (score_f := _valid_decided_score(r[4])) is not None:
            ls_v = None if r[5] is None else str(r[5])
            rr_v = None if r[6] is None else str(r[6])
            q_src = str(r[9] or "manual").strip().lower() if len(r) > 9 else "manual"
            kept.append((str(r[7] or ""), str(r[8] or ""), (ul, sl, ur, sr, score_f, ls_v, rr_v, q_src)))
    kept.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in kept]


def _query_scored_features(
    con: DuckCon,
    scored_src: str,
    lbl_rows: list[tuple[str, str, str, str, float, str | None, str | None, str]],
    preferred_uid: str | None,
) -> dict[int, tuple[float, tuple[float, ...]]]:
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    desc_rows = con.execute(
        f"DESCRIBE {escape_identifier(scored_src.strip(chr(34)))}" if is_tbl else f"DESCRIBE FROM {scored_src}"
    ).fetchall()
    cols = [str(r[0]) for r in desc_rows]
    col_types = {str(r[0]).lower(): str(r[1]).strip().upper() for r in desc_rows}
    ul_col = resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    ur_col = resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    prob_col = next((c for c in cols if c.lower() == "match_probability"), None)
    mw_col = next((c for c in cols if c.lower() == "match_weight"), None)
    gamma_cols = sorted(c for c in cols if c.lower().startswith("gamma_"))
    alias = f"_fuse_stack_c_{uuid.uuid4().hex[:8]}"
    con.register(
        alias,
        pa.table(
            {
                "_idx": list(range(len(lbl_rows))),
                "uid_l": [r[0] for r in lbl_rows],
                "src_l": [r[1] for r in lbl_rows],
                "uid_r": [r[2] for r in lbl_rows],
                "src_r": [r[3] for r in lbl_rows],
            }
        ),
    )
    try:
        q_a = escape_identifier(alias)
        t_l, t_r = col_types.get(ul_col.lower(), ""), col_types.get(ur_col.lower(), "")
        w_src = _scored_src_match_clause("source_dataset_l" in col_types and "source_dataset_r" in col_types)
        p_sql = (
            f"MAX(CAST(s.{escape_identifier(prob_col)} AS DOUBLE)) FILTER (WHERE isfinite(CAST(s.{escape_identifier(prob_col)} AS DOUBLE)))"
            if prob_col
            else "NULL::DOUBLE"
        )
        w_sql = (
            f"MAX(CAST(s.{escape_identifier(mw_col)} AS DOUBLE)) FILTER (WHERE isfinite(CAST(s.{escape_identifier(mw_col)} AS DOUBLE)))"
            if mw_col
            else "NULL::DOUBLE"
        )
        g_sql = "".join(
            f", COALESCE(MAX(CAST(s.{escape_identifier(gc)} AS DOUBLE)) FILTER (WHERE isfinite(CAST(s.{escape_identifier(gc)} AS DOUBLE))), 0.0::DOUBLE)"
            for gc in gamma_cols
        )
        sql = (
            f"WITH exp AS ("  # noqa: S608
            f"SELECT _idx, {_cast_scored_uid('uid_l', t_l)} AS ul, {_cast_scored_uid('uid_r', t_r)} AS ur, src_l, src_r FROM {q_a} "
            f"UNION ALL SELECT _idx, {_cast_scored_uid('uid_r', t_l)} AS ul, {_cast_scored_uid('uid_l', t_r)} AS ur, src_r AS src_l, src_l AS src_r FROM {q_a}"
            f") SELECT e._idx, {p_sql}, {w_sql}{g_sql} FROM exp e INNER JOIN {scored_src} s "
            f"ON s.{escape_identifier(ul_col)} = e.ul AND s.{escape_identifier(ur_col)} = e.ur{w_src} GROUP BY e._idx"
        )
        out: dict[int, tuple[float, tuple[float, ...]]] = {}
        for row in con.execute(sql).fetchall():
            p_clean, w_clean = _to_prob_and_weight(row[1], row[2])
            gammas = tuple(
                float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else 0.0 for v in row[3:]
            )
            # Avoid leaking Splink match_weight into Cleanlab OOF features when independent gamma_* vectors exist
            feats = gammas if gammas else (w_clean,)
            out[int(row[0])] = (p_clean, feats)
        return out
    finally:
        with contextlib.suppress(Exception):
            con.unregister(alias)


def _load_labeled_scored_pairs(
    store: ProjectStore, session: Session, *, label_set_id: str | None, model_version: str | None
) -> tuple[ModelVersion | None, list[_LabeledScoredPair]]:
    mv = get_model_version(session, model_version)
    mv_ver = mv.version if mv is not None else None
    cfg = store.read_config()
    lbl_rows = _fetch_decided_labels(session, label_set_id, cfg=cfg)
    if not lbl_rows:
        return mv, []
    scored_src = find_scored_source(store, mv_ver, fallback_any=(mv_ver is None), include_pool=True)
    if scored_src is None:
        return mv, []
    pref_uid = preferred_uid_from_cfg(cfg)
    con = store.get_duckdb_cursor()
    try:
        matched = _query_scored_features(con, scored_src, lbl_rows, pref_uid)
    finally:
        con.close()
    pairs = [
        _LabeledScoredPair(
            uid_l=r[0],
            src_l=r[1],
            uid_r=r[2],
            src_r=r[3],
            clerical_match_score=r[4],
            binary_label=1 if r[4] >= 0.5 else 0,
            predicted_probability=matched[i][0],
            features=matched[i][1],
            label_set_id=r[5],
            round_id=r[6],
            queue_source=r[7],
        )
        for i, r in enumerate(lbl_rows)
        if i in matched
    ]
    return mv, pairs


def _compute_active_importance_weights(
    store: ProjectStore, mv_ver: str | None, rows: Sequence[_LabeledScoredPair], *, bins: int = 10
) -> tuple[list[float] | None, float | None]:
    """Compute bounded population/sample density-ratio weights when active-learning queue labels are present."""
    if not rows or not any(r.queue_source in _ACTIVE_QUEUE_SOURCES for r in rows):
        return None, None
    scored_src = find_scored_source(store, mv_ver, fallback_any=(mv_ver is None), include_pool=True)
    if scored_src is None:
        return None, None
    con = store.get_duckdb_cursor()
    try:
        is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
        desc_q = f"DESCRIBE {escape_identifier(scored_src.strip(chr(34)))}" if is_tbl else f"DESCRIBE FROM {scored_src}"
        cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(desc_q).fetchall()}
        prob_sql = match_probability_sql(scored_src, cols)
        if prob_sql is None:
            return None, None
        hist_sql = (
            f"SELECT LEAST({bins - 1}, GREATEST(0, CAST(FLOOR(LEAST(1.0, GREATEST(0.0, CAST(match_probability AS DOUBLE))) * {bins}) AS INTEGER))) AS b, "  # noqa: S608
            f"COUNT(*)::DOUBLE FROM ({prob_sql}) AS _s "
            f"WHERE match_probability IS NOT NULL AND isfinite(CAST(match_probability AS DOUBLE)) GROUP BY 1"
        )
        pop_hist = {int(b): float(c) for b, c in con.execute(hist_sql).fetchall()}
    finally:
        con.close()
    pop_tot = sum(pop_hist.values())
    if pop_tot <= 0.0:
        return None, None
    samp_hist: dict[int, float] = {}
    row_bins: list[int] = []
    for r in rows:
        b_idx = min(bins - 1, max(0, int(r.predicted_probability * bins)))
        row_bins.append(b_idx)
        samp_hist[b_idx] = samp_hist.get(b_idx, 0.0) + 1.0
    n_s = float(len(rows))
    raw_ws = [
        min(10.0, max(0.1, (pop_hist.get(b_idx, 0.0) / pop_tot) / (samp_hist[b_idx] / n_s)))
        if pop_hist.get(b_idx, 0.0) > 0.0
        else 0.1
        for b_idx in row_bins
    ]
    mean_w = sum(raw_ws) / len(raw_ws)
    norm_ws = [w / mean_w for w in raw_ws] if mean_w > 0.0 else [1.0] * len(raw_ws)
    if all(abs(w - norm_ws[0]) <= 1e-6 for w in norm_ws):
        return None, None
    return norm_ws, max(10.0 / max(mean_w, 1e-6), max(norm_ws))


def _oof_beta_calibrated_probs(
    raw_probs: Sequence[float], ys: Sequence[int], *, max_eta: float, weights: Sequence[float] | None, seed: int
) -> list[float]:
    n = len(raw_probs)
    pos = [i for i, y in enumerate(ys) if y == 1]
    neg = [i for i, y in enumerate(ys) if y == 0]
    k = min(5, len(pos), len(neg))
    if k < 2:
        a, b, c, _, _ = fit_asymmetric_beta_calibration(raw_probs, ys, max_eta=max_eta, weights=weights)
        return apply_beta_calibration(raw_probs, a, b, c)
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    fold_ids = [0] * n
    for rank, idx in enumerate(pos):
        fold_ids[idx] = rank % k
    for rank, idx in enumerate(neg):
        fold_ids[idx] = rank % k
    oof = [0.5] * n
    for f in range(k):
        tr_idx = [i for i in range(n) if fold_ids[i] != f]
        va_idx = [i for i in range(n) if fold_ids[i] == f]
        tr_w = [weights[i] for i in tr_idx] if weights is not None else None
        a, b, c, _, _ = fit_asymmetric_beta_calibration(
            [raw_probs[i] for i in tr_idx], [ys[i] for i in tr_idx], max_eta=max_eta, weights=tr_w
        )
        va_cal = apply_beta_calibration([raw_probs[i] for i in va_idx], a, b, c)
        for idx, val in zip(va_idx, va_cal, strict=True):
            oof[idx] = val
    return oof


def _stratified_beta_ltt_split(
    rows: Sequence[_LabeledScoredPair], *, seed: int, fit_fraction: float = 0.30
) -> tuple[list[int], list[int]]:
    pos = [i for i, r in enumerate(rows) if r.binary_label == 1]
    neg = [i for i, r in enumerate(rows) if r.binary_label == 0]
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_fit_pos = max(1, round(len(pos) * fit_fraction)) if len(pos) >= 2 else 0
    n_fit_neg = max(1, round(len(neg) * fit_fraction)) if len(neg) >= 2 else 0
    fit_idx = sorted(pos[:n_fit_pos] + neg[:n_fit_neg])
    cert_idx = sorted(pos[n_fit_pos:] + neg[n_fit_neg:])
    return fit_idx, cert_idx


def _calibration_reliability(
    probs: Sequence[float],
    ys: Sequence[int],
    bins: int,
    *,
    weights: Sequence[float] | None = None,
    eta_01: float = 0.0,
    eta_10: float = 0.0,
) -> tuple[float, float, list[CalibrationReliabilityBin]]:
    ws = [1.0] * len(probs) if weights is None else list(weights)
    w_tot = sum(ws)
    denom_noise = max(1e-6, 1.0 - eta_01 - eta_10)
    brier_acc = 0.0
    buckets: list[list[tuple[float, float, float]]] = [[] for _ in range(bins)]
    for p, y, w in zip(probs, ys, ws, strict=True):
        y_hat = (float(y) - eta_01) / denom_noise
        brier_acc += w * (p * p + (1.0 - 2.0 * p) * y_hat)
        idx = min(bins - 1, max(0, int(p * bins)))
        buckets[idx].append((p, y_hat, w))
    brier = min(1.0, max(0.0, brier_acc / max(1e-12, w_tot)))
    ece = 0.0
    rel_bins: list[CalibrationReliabilityBin] = []
    for i, bkt in enumerate(buckets):
        if not bkt:
            continue
        bw = sum(w for _, _, w in bkt)
        mean_p = sum(p * w for p, _, w in bkt) / bw
        emp_r = min(1.0, max(0.0, sum(yh * w for _, yh, w in bkt) / bw))
        ece += (bw / max(1e-12, w_tot)) * abs(mean_p - emp_r)
        rel_bins.append(
            CalibrationReliabilityBin(
                bin_lower=round(i / bins, 6),
                bin_upper=round((i + 1) / bins, 6),
                count=len(bkt),
                mean_predicted=round(min(1.0, max(0.0, mean_p)), 6),
                empirical_positive_rate=round(emp_r, 6),
            )
        )
    return round(min(1.0, ece), 6), round(brier, 6), rel_bins


def _zone_empirical_stats(
    probs: Sequence[float], ys: Sequence[int], weights: Sequence[float] | None, tau_lo: float, tau_hi: float
) -> tuple[int, int, int, float | None, float | None]:
    ws = [1.0] * len(probs) if weights is None else list(weights)
    n_rej = n_clr = n_acc = 0
    w_acc = w_fp = w_rej = w_fn = 0.0
    for p, y, w in zip(probs, ys, ws, strict=True):
        if p >= tau_hi:
            n_acc += 1
            w_acc += w
            w_fp += w * (1 - y)
        elif p <= tau_lo:
            n_rej += 1
            w_rej += w
            w_fn += w * y
        else:
            n_clr += 1
    emp_fdr = round(w_fp / w_acc, 6) if w_acc > 0.0 else None
    emp_fnr = round(w_fn / w_rej, 6) if w_rej > 0.0 else None
    return n_rej, n_clr, n_acc, emp_fdr, emp_fnr


def _apply_saved_beta(mv: ModelVersion | None, raw_probs: Sequence[float]) -> list[float]:
    if mv is None or not mv.metrics_json:
        return list(raw_probs)
    bc = mv.metrics_json.get("beta_calibration")
    if not isinstance(bc, Mapping) or not all(isinstance(bc.get(k), (int, float)) for k in ("a", "b", "c")):
        return list(raw_probs)
    return apply_beta_calibration(raw_probs, float(bc["a"]), float(bc["b"]), float(bc["c"]))
