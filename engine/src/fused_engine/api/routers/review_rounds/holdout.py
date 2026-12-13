"""Stratified 4-band holdout sampling and completion guard helpers for review rounds."""

from __future__ import annotations

import contextlib
import math
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from fastapi import status
from sqlalchemy import select, text

from fused_engine.api.deps import prob
from fused_engine.api.routers.review_common import is_holdout_round, round_labeled_counts, round_to_response
from fused_engine.api.routers.review_rounds.sampling import (
    _canon_batch_src,
    _describe_pool_source,
    _nonempty_table,
    _norm_src_sql,
    _PoolSourceMeta,
    _resolve_active_pool_sources,
)
from fused_engine.predict import scored_files_cover_cutpoint
from fused_engine.review import compute_oasis_f1_propensities_duckdb, estimate_active_inference_metrics_duckdb
from fused_engine.schemas import HoldoutSampleRequest
from fused_engine.schemas.review_outputs import (
    HoldoutSampleDetailResponse,
    OasisActiveInferenceMetrics,
    ReviewRoundDetailResponse,
)
from fused_engine.sqlutil import (
    canonical_source_name,
    escape_identifier,
    match_probability_sql,
    match_weight_to_probability,
    preferred_uid_from_cfg,
    resolve_project_seed,
    sql_str,
)
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound, _uuid7_str, version_variants
from fused_engine.training import discover_holdout_pair_files

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.store import ProjectStore


def _holdout_round_annotation_counts(session: Session, rr: ReviewRound) -> tuple[int, int]:
    row = session.execute(
        text(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN clerical_match_score IS NOT NULL THEN 1 ELSE 0 END), 0) FROM labels_current WHERE label_set_id = :lsid AND round_id = :rid"
        ),
        {"lsid": rr.label_set_id, "rid": rr.id},
    ).fetchone()
    return (int(row[0] or 0), int(row[1] or 0)) if row else (0, 0)


def _ensure_holdout_round_completable(session: Session, rr: ReviewRound, label_set_kind: str | None) -> None:
    if not is_holdout_round(rr, label_set_kind):
        return
    total_target = len(rr.record_ids_json or [])
    if total_target <= 0:
        return
    annotated, decided = _holdout_round_annotation_counts(session, rr)
    if annotated < total_target or decided < 1:
        raise prob(
            status.HTTP_409_CONFLICT,
            "HOLDOUT_INCOMPLETE",
            f"Cannot complete holdout round: {annotated} of {total_target} pairs annotated ({decided} decided).",
            "Annotate all sampled holdout pairs (with at least one Match or Non-Match decision) or abort the round.",
        )


def _parse_holdout_sample_request(req: HoldoutSampleRequest | None) -> tuple[HoldoutSampleRequest, list[float], int]:
    eff = req or HoldoutSampleRequest()
    cuts = [float(x) for x in eff.cutpoints]
    if len(cuts) != 3 or not all(math.isfinite(c) for c in cuts) or not (cuts[0] < cuts[1] < cuts[2]):
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_CUTPOINTS",
            f"Cutpoints must be 3 strictly ascending finite numbers, got {eff.cutpoints!r}.",
            "Provide 3 ascending cutpoints such as [-4.0, 0.0, 4.0].",
        )
    return eff, cuts, int(eff.n_per_band)


def _holdout_response_from_round(
    rr_resp: ReviewRoundDetailResponse, cuts: list[float], message: str
) -> HoldoutSampleDetailResponse:
    md = rr_resp.metrics_delta if isinstance(rr_resp.metrics_delta, Mapping) else {}
    raw_nh = md.get("N_h")
    raw_ns = md.get("n_sampled")
    nh = [int(x) for x in raw_nh if isinstance(x, (int, float))] if isinstance(raw_nh, list) else []
    ns = [int(x) for x in raw_ns if isinstance(x, (int, float))] if isinstance(raw_ns, list) else []
    return HoldoutSampleDetailResponse(
        status="ready",
        round_id=rr_resp.id,
        label_set_id=rr_resp.label_set_id,
        round=rr_resp,
        cutpoints=cuts,
        N_h=nh,
        n_sampled=ns,
        total_sampled=len(rr_resp.record_ids),
        message=message,
    )


def _norm_holdout_row_counts(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    return {
        ck: int(v)
        for k, v in raw.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and (ck := canonical_source_name(str(k)).lower())
    }


def _holdout_round_matches(
    rr: ReviewRound,
    cuts: list[float],
    per_band: int,
    eff_seed: int,
    cur_bhash: str,
    mv_variants: set[str],
    cur_row_counts: Mapping[str, int] | None = None,
) -> bool:
    md = rr.metrics_delta_json if isinstance(rr.metrics_delta_json, Mapping) else {}
    if md.get("kind") != "holdout_4band" or not rr.record_ids_json or md.get("cutpoints") != cuts:
        return False
    if md.get("n_per_band") is not None and int(md["n_per_band"]) != per_band:
        return False
    if resolve_project_seed(override_seed=md.get("seed")) != eff_seed:
        return False
    if cur_bhash and md.get("blocking_hash") and str(md["blocking_hash"]) != cur_bhash:
        return False
    ho_counts = _norm_holdout_row_counts(md.get("source_row_counts"))
    if ho_counts and cur_row_counts and dict(cur_row_counts) != ho_counts:
        return False
    return not mv_variants or rr.model_in_version in mv_variants


@retriable_uow()
def _find_or_create_holdout_set_and_round(
    store: ProjectStore,
    eff_req: HoldoutSampleRequest,
    cuts: list[float],
    per_band: int,
    cur_bhash: str,
    eff_seed: int,
    cur_row_counts: Mapping[str, int] | None = None,
) -> tuple[str, ReviewRoundDetailResponse | None]:
    mv_variants = set(version_variants(eff_req.model_version)) if eff_req.model_version else set()
    with store.get_sqlite_session() as session:
        ho_sets = list(
            session.scalars(select(LabelSet).where(LabelSet.kind == "holdout").order_by(LabelSet.created_at.desc()))
        )
        ho_ids = [s.id for s in ho_sets]
        if not eff_req.force_resample and ho_ids:
            rounds = list(
                session.scalars(
                    select(ReviewRound)
                    .where(ReviewRound.label_set_id.in_(ho_ids), ReviewRound.status != "aborted")
                    .order_by(ReviewRound.started_at.desc())
                )
            )
            for rr in rounds:
                if _holdout_round_matches(rr, cuts, per_band, eff_seed, cur_bhash, mv_variants, cur_row_counts):
                    cnt = round_labeled_counts(session, [rr.id], store=store).get(rr.id, 0)
                    return str(rr.label_set_id), round_to_response(rr, labeled_count=cnt, label_set_kind="holdout")
        for cand_ls in ho_sets:
            has_rr = (
                session.scalar(select(ReviewRound.id).where(ReviewRound.label_set_id == cand_ls.id).limit(1))
                is not None
            )
            has_lbl = session.scalar(select(Label.id).where(Label.label_set_id == cand_ls.id).limit(1)) is not None
            if not has_rr and not has_lbl:
                return str(cand_ls.id), None
        ls = LabelSet(id=_uuid7_str(), name=eff_req.label_set_name, kind="holdout", created_at=datetime.now(UTC))
        session.add(ls)
        session.commit()
        return str(ls.id), None


def _ensure_holdout_pipeline_ready(cfg: Mapping[str, Any], mv: ModelVersion | None) -> None:
    sdict = mv.settings_json if mv is not None and isinstance(mv.settings_json, Mapping) else {}
    has_blocking = bool(cfg.get("blocking") or sdict.get("blocking_rules_to_generate_predictions"))
    has_comps = bool(cfg.get("comparisons") or sdict.get("comparisons"))
    if not has_blocking or not has_comps:
        raise prob(
            status.HTTP_409_CONFLICT,
            "MISSING_PIPELINE_CONFIG",
            "Blocking rules and comparisons are required to generate a holdout measuring sample.",
            "Configure blocking rules and comparisons in Match Settings before building the measuring dataset.",
        )


def _resolve_sync_holdout_sources(
    con: DuckCon, store: ProjectStore, mv: ModelVersion | None, cfg: Mapping[str, Any], *, min_cutpoint: float = -4.0
) -> tuple[str, Any, Any | None]:
    if mv is None:
        return "", None, None
    bhash, bfiles, sfiles = discover_holdout_pair_files(con, store, mv, cfg)
    if bfiles and sfiles:
        return (bhash, bfiles, sfiles) if scored_files_cover_cutpoint(sfiles, min_cutpoint) else (bhash, None, None)
    raw_rules = cfg.get("blocking") or (mv.settings_json or {}).get("blocking_rules_to_generate_predictions") or []
    if not raw_rules and _nonempty_table(con, "scored_pairs"):
        b_tbl = "blocked_pairs" if _nonempty_table(con, "blocked_pairs") else None
        return bhash, b_tbl, "scored_pairs"
    return bhash, None, None


def _pool_prob_source_sql(con: DuckCon, pool_src: Any) -> str | None:
    if isinstance(pool_src, list):
        if not pool_src:
            return None
        cols = {c.lower(): c for c in con.read_parquet(pool_src, union_by_name=True).columns}
        src_expr = f"read_parquet([{', '.join(sql_str(p) for p in pool_src)}], union_by_name=true)"
    elif isinstance(pool_src, str) and pool_src:
        cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {escape_identifier(pool_src)}").fetchall()}
        src_expr = escape_identifier(pool_src)
    else:
        return None
    return match_probability_sql(src_expr, cols)


def _load_active_decided_labels(
    store: ProjectStore, label_set_id: str | None = None
) -> list[tuple[str, str, str, str, float]]:
    sql = (
        "SELECT lc.src_l, CAST(lc.uid_l AS TEXT), lc.src_r, CAST(lc.uid_r AS TEXT), lc.clerical_match_score "
        "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
        "WHERE ls.kind != 'holdout' AND lc.clerical_match_score IS NOT NULL"
    )
    params: dict[str, Any] = {}
    if label_set_id:
        sql += " AND lc.label_set_id = :lsid"
        params["lsid"] = label_set_id
    sql += " ORDER BY lc.created_at DESC, lc.id DESC"
    with store.get_sqlite_session() as session:
        rows = session.execute(text(sql), params).fetchall()
    out: list[tuple[str, str, str, str, float]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for sl, ul, sr, ur, raw_score in rows:
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            continue
        score = float(raw_score)
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            continue
        s1, u1 = _canon_batch_src(sl), str(ul)
        s2, u2 = _canon_batch_src(sr), str(ur)
        key = (s1, u1, s2, u2) if (s1, u1) <= (s2, u2) else (s2, u2, s1, u1)
        if key not in seen:
            seen.add(key)
            out.append((*key, 1.0 if score >= 0.5 else 0.0))
    return out


def _run_oasis_metrics_with_labels(
    con: DuckCon, meta: _PoolSourceMeta, decided: list[tuple[str, str, str, str, float]], thr_p: float
) -> dict[str, float] | None:
    pop_tbl = f"_fuse_oasis_pop_{uuid.uuid4().hex[:10]}"
    lbl_tbl = f"_fuse_oasis_lbl_{uuid.uuid4().hex[:10]}"
    q_pop, q_lbl = escape_identifier(pop_tbl), escape_identifier(lbl_tbl)
    q_uid_l, q_uid_r = escape_identifier(meta.uid_l), escape_identifier(meta.uid_r)
    ns_l, ns_r = _norm_src_sql(meta.src_l_expr), _norm_src_sql(meta.src_r_expr)
    prop_tbl: str | None = None
    lbl_registered = False
    try:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {q_pop} AS "  # noqa: S608
            f"SELECT ROW_NUMBER() OVER (ORDER BY ns_l ASC, u_l ASC, ns_r ASC, u_r ASC) - 1 AS row_idx, "
            f"       ns_l, u_l, ns_r, u_r, match_probability "
            f"FROM ("
            f"  SELECT {ns_l} AS ns_l, CAST({q_uid_l} AS VARCHAR) AS u_l, "
            f"         {ns_r} AS ns_r, CAST({q_uid_r} AS VARCHAR) AS u_r, "
            f"         LEAST(1.0, GREATEST(0.0, CAST({meta.mp_expr} AS DOUBLE))) AS match_probability "
            f"  FROM {meta.src_expr} "
            f"  WHERE ({meta.mp_expr}) IS NOT NULL AND isfinite(CAST({meta.mp_expr} AS DOUBLE))"
            f")"
        )
        prop_tbl, n_pop = compute_oasis_f1_propensities_duckdb(
            con,
            f"SELECT row_idx, match_probability FROM {q_pop}",  # noqa: S608
            prob_col="match_probability",
            threshold_p=thr_p,
            order_by="row_idx ASC",
        )
        if n_pop <= 0:
            return None
        lbl_rows: list[tuple[int, str, str, str, str, float]] = []
        for idx, (s1, u1, s2, u2, y_val) in enumerate(decided):
            lbl_rows.append((idx, s1, u1, s2, u2, y_val))
            if (s1, u1) != (s2, u2):
                lbl_rows.append((idx, s2, u2, s1, u1, y_val))
        con.register(
            lbl_tbl,
            pa.table(
                {
                    "lbl_idx": pa.array([r[0] for r in lbl_rows], type=pa.int64()),
                    "s1": pa.array([r[1] for r in lbl_rows], type=pa.string()),
                    "u1": pa.array([r[2] for r in lbl_rows], type=pa.string()),
                    "s2": pa.array([r[3] for r in lbl_rows], type=pa.string()),
                    "u2": pa.array([r[4] for r in lbl_rows], type=pa.string()),
                    "y": pa.array([r[5] for r in lbl_rows], type=pa.float64()),
                }
            ),
        )
        lbl_registered = True
        q_prop = escape_identifier(prop_tbl)
        join_pred = (
            "p.u_l = l.u1 AND p.u_r = l.u2 "
            "AND (l.s1 = 'default' OR p.ns_l = 'default' OR p.ns_l = l.s1) "
            "AND (l.s2 = 'default' OR p.ns_r = 'default' OR p.ns_r = l.s2)"
        )
        matched = con.execute(
            f"SELECT p.match_probability, l.y, COALESCE(pr.propensity, 1.0 / CAST({int(n_pop)} AS DOUBLE)) "  # noqa: S608
            f"FROM {q_lbl} l "
            f"JOIN {q_pop} p ON ({join_pred}) "
            f"LEFT JOIN {q_prop} pr ON pr.row_idx = p.row_idx "
            f"QUALIFY ROW_NUMBER() OVER (PARTITION BY l.lbl_idx ORDER BY p.row_idx ASC) = 1"
        ).fetchall()
        sample_rows = [
            (float(r[0]), float(r[1]), float(r[2]))
            for r in matched
            if r[2] is not None and math.isfinite(float(r[2])) and float(r[2]) > 0.0
        ]
        return estimate_active_inference_metrics_duckdb(
            con,
            f"SELECT match_probability FROM {q_pop}",  # noqa: S608
            sample_rows,
            threshold_p=thr_p,
        )
    finally:
        if lbl_registered:
            with contextlib.suppress(Exception):
                con.unregister(lbl_tbl)
        for t in (pop_tbl, prop_tbl):
            if t:
                with contextlib.suppress(Exception):
                    con.execute(f"DROP TABLE IF EXISTS {escape_identifier(t)}")


def _compute_round_oasis_metrics(
    store: ProjectStore, model_ver: str, threshold_w: float, *, label_set_id: str | None = None
) -> OasisActiveInferenceMetrics | None:
    if not math.isfinite(float(threshold_w)):
        return None
    thr_p = match_weight_to_probability(float(threshold_w))
    decided: list[tuple[str, str, str, str, float]] = []
    with contextlib.suppress(Exception):
        decided = _load_active_decided_labels(store, label_set_id=label_set_id)
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
        pool_src, _ = _resolve_active_pool_sources(con, store, model_ver)
        res: dict[str, float] | None = None
        if decided:
            pref_uid = preferred_uid_from_cfg(store.read_config())
            meta = _describe_pool_source(con, pool_src, preferred_uid=pref_uid)
            if meta is not None and meta.has_scores:
                res = _run_oasis_metrics_with_labels(con, meta, decided, thr_p)
        if res is None:
            if not (prob_sql := _pool_prob_source_sql(con, pool_src)):
                return None
            res = estimate_active_inference_metrics_duckdb(con, prob_sql, [], threshold_p=thr_p)
        if res["population_size"] <= 0.0:
            return None
        return OasisActiveInferenceMetrics(
            precision=res["precision"],
            recall=res["recall"],
            f1=res["f1"],
            tp=max(0.0, res["tp"]),
            fp=max(0.0, res["fp"]),
            fn=max(0.0, res["fn"]),
            total_matches=max(0.0, res["total_matches"]),
            sample_size=int(res["sample_size"]),
            population_size=int(res["population_size"]),
        )
    return None
