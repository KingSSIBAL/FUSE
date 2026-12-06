"""Unfloored Linker scoring, Horvitz-Thompson holdout evaluation, and clerical KPI helpers."""

from __future__ import annotations

import contextlib
import json
import math
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import pyarrow as pa
from fastapi import status
from sqlalchemy import select

from fused_engine.api.deps import preferred_uid_from_cfg, prob, reconcile_link_type
from fused_engine.api.routers.dashboard_stats import attach_holdout_intervals
from fused_engine.cache import get_cache_generation
from fused_engine.review import estimate_active_inference_metrics_duckdb
from fused_engine.schemas import BenchmarkErrorPair
from fused_engine.splink_layer import _compat as _sc
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import drop_temp_views, prepare_widened_multisource_views
from fused_engine.splink_layer.tf import materialize_tf_tables
from fused_engine.splink_layer.training import (
    compute_horvitz_thompson_truth_space_from_scored,
    compute_splink_truth_space_from_scored,
    cutpoint_band_case_sql,
    extract_truth_space_metrics_at_threshold,
    score_holdout_labels_with_linker,
)
from fused_engine.sqlutil import (
    canonical_source_name,
    escape_identifier,
    project_select_sql,
    resolve_input_tables,
    resolve_pair_id_col,
    resolve_unique_id_col,
)
from fused_engine.storage.models import ModelVersion
from fused_engine.storage.store import find_scored_source_for_con

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from splink import Linker

    from fused_engine.storage.store import ProjectStore

from fused_engine.api.routers.dashboard_holdout_context import (
    _HOLDOUT_CACHE_LOCK,
    _HOLDOUT_SCORED_CACHE,
    _INT_TYPES,
    _UNSURE_SCORE_SENTINEL,
    HoldoutEvalContext,
    load_sqlite_label_rows,
    logger,
)


def _scored_src_where_sql(has_src: bool) -> str:
    if not has_src:
        return ""
    ns = "LOWER(regexp_replace(TRIM({s}), '^(src_|norm_)', '', 'i'))"
    nl = "LOWER(regexp_replace(TRIM({l}), '^(src_|norm_)', '', 'i'))"
    src_eq = f"({ns} IN ('', 'default') OR {nl} IN ('', 'default') OR {ns} = {nl})"
    s_l = "COALESCE(CAST(s.source_dataset_l AS VARCHAR), '')"
    s_r = "COALESCE(CAST(s.source_dataset_r AS VARCHAR), '')"
    return f" WHERE {src_eq.format(s=s_l, l='e.src_l')} AND {src_eq.format(s=s_r, l='e.src_r')}"


def _cast_uid(expr: str, col_type: str) -> str:
    return f"TRY_CAST({expr} AS {col_type})" if col_type in _INT_TYPES else expr


def _holdout_band_col_sql(mw_expr: str, cutpoints: Sequence[float], strict_bands: bool) -> str:
    return (
        "l.band_id"
        if strict_bands
        else f"CASE WHEN l.band_id >= 0 THEN l.band_id ELSE {cutpoint_band_case_sql(mw_expr, cutpoints)} END"
    )


def _build_scored_labels_join_sql(
    con: Any,
    scored_src: str,
    q_tbl: str,
    preferred_uid: str | None,
    *,
    include_band: bool = False,
    include_ids: bool = False,
    cutpoints: Sequence[float] = (),
    strict_bands: bool = False,
) -> str:
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    desc_q = f"DESCRIBE {escape_identifier(scored_src.strip(chr(34)))}" if is_tbl else f"DESCRIBE FROM {scored_src}"
    desc_rows = con.execute(desc_q).fetchall()
    sp_cols = [str(r[0]) for r in desc_rows]
    col_types = {str(r[0]).lower(): str(r[1]).strip().upper() for r in desc_rows}
    ul_col = resolve_pair_id_col(sp_cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    ur_col = resolve_pair_id_col(sp_cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    t_l, t_r = col_types.get(ul_col.lower(), ""), col_types.get(ur_col.lower(), "")
    c_fl, c_fr = _cast_uid("l.uid_l", t_l), _cast_uid("l.uid_r", t_r)
    c_rl, c_rr = _cast_uid("l.uid_r", t_l), _cast_uid("l.uid_l", t_r)
    w_src = _scored_src_where_sql("source_dataset_l" in col_types and "source_dataset_r" in col_types)
    mw_expr = "COALESCE(MAX(CAST(m.match_weight AS DOUBLE)), -999.0::DOUBLE)"
    cte = (
        f"WITH expanded AS ("  # noqa: S608
        f"SELECT l._lbl_id, {c_fl} AS uid_l, {c_fr} AS uid_r, l.src_l, l.src_r FROM {q_tbl} l "
        f"UNION ALL "
        f"SELECT l._lbl_id, {c_rl} AS uid_l, {c_rr} AS uid_r, l.src_r AS src_l, l.src_l AS src_r FROM {q_tbl} l"
        f"), matched AS ("
        f"SELECT e._lbl_id, s.match_weight FROM expanded e INNER JOIN {scored_src} s "
        f"ON s.{escape_identifier(ul_col)} = e.uid_l AND s.{escape_identifier(ur_col)} = e.uid_r{w_src}"
        f") "
    )
    if not include_band:
        id_cols, grp_ids = (
            ("l.uid_l, l.uid_r, l.src_l, l.src_r, ", ", l.uid_l, l.uid_r, l.src_l, l.src_r")
            if include_ids
            else ("", "")
        )
        return (
            f"{cte}SELECT {id_cols}CAST(l.clerical_match_score AS DOUBLE) AS clerical_match_score, "  # noqa: S608
            f"COALESCE(BOOL_OR(m.match_weight IS NOT NULL), FALSE) AS found_by_blocking_rules, {mw_expr} AS match_weight "
            f"FROM {q_tbl} l LEFT JOIN matched m ON l._lbl_id = m._lbl_id GROUP BY l._lbl_id, l.clerical_match_score{grp_ids}"
        )
    band_col = _holdout_band_col_sql(mw_expr, cutpoints, strict_bands)
    return (
        f"{cte}SELECT l.uid_l, l.uid_r, l.src_l, l.src_r, CAST(l.clerical_match_score AS DOUBLE) AS clerical_match_score, "  # noqa: S608
        f"COALESCE(BOOL_OR(m.match_weight IS NOT NULL), FALSE) AS found_by_blocking_rules, {mw_expr} AS match_weight, "
        f"{band_col} AS band_id "
        f"FROM {q_tbl} l LEFT JOIN matched m ON l._lbl_id = m._lbl_id "
        f"GROUP BY l._lbl_id, l.uid_l, l.uid_r, l.src_l, l.src_r, l.clerical_match_score, l.band_id"
    )


@contextlib.contextmanager
def sqlite_labels_predictions_sql(
    db: Any,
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
    con: object,
    session: object,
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
                compute_splink_truth_space_from_scored(
                    con,  # type: ignore[arg-type]
                    sql,
                    total_labels=None,
                    match_weight_round_to_nearest=None,
                ),
                threshold_weight=threshold_w,
            )
        except Exception:
            return fallback_zero


def _side_band_candidates(raw_src: str, raw_uid: str, single_src: str | None) -> tuple[list[str], list[str]]:
    s_low = raw_src.strip().lower()
    cs = canonical_source_name(s_low) or "default"
    ss = (single_src or "").strip().lower()
    extra = [ss, f"src_{ss}", f"norm_{ss}"] if ss else []
    srcs = [x for x in dict.fromkeys([cs, "default", *extra, s_low, f"src_{cs}", f"norm_{cs}"]) if x]
    u = raw_uid.strip()
    uids = [u, u.lower()]
    if ":" in u:
        pfx, bare = u.split(":", 1)
        p_low = pfx.strip().lower()
        if p_low in srcs or canonical_source_name(p_low) in srcs:
            uids.extend((bare, bare.lower()))
    return srcs, list(dict.fromkeys(uids))


def _iter_holdout_band_keys(
    sl_list: Sequence[str],
    ul_list: Sequence[str],
    sr_list: Sequence[str],
    ur_list: Sequence[str],
    single_src: str | None,
) -> Iterator[str]:
    for ul in ul_list:
        for ur in ur_list:
            for sl in sl_list:
                for sr in sr_list:
                    yield f"{sl}:::{ul}:::{sr}:::{ur}"
                    yield f"{sr}:::{ur}:::{sl}:::{ul}"
                    yield f"{sl}:{ul}:{sr}:{ur}"
                    yield f"{sr}:{ur}:{sl}:{ul}"
            if single_src is not None:
                yield f"{ul}:{ur}"
                yield f"{ur}:{ul}"


def _lookup_holdout_band(
    pair_band_ci: Mapping[str, int], src_l: str, uid_l: str, src_r: str, uid_r: str, single_src: str | None
) -> int:
    if not pair_band_ci:
        return -1
    sl_list, ul_list = _side_band_candidates(src_l, uid_l, single_src)
    sr_list, ur_list = _side_band_candidates(src_r, uid_r, single_src)
    for cand in _iter_holdout_band_keys(sl_list, ul_list, sr_list, ur_list, single_src):
        if (hit := pair_band_ci.get(cand)) is not None:
            return int(hit)
    return -1


def compute_kish_effective_n(holdout_ctx: HoldoutEvalContext | None, single_src: str | None = None) -> float | None:
    if holdout_ctx is None or not holdout_ctx.rows:
        return None
    if not holdout_ctx.band_populations:
        return float(len(holdout_ctx.rows))
    band_n: dict[int, int] = {}
    for uid_l, uid_r, _, src_l, src_r in holdout_ctx.rows:
        b = _lookup_holdout_band(holdout_ctx.pair_band_ci, src_l, uid_l, src_r, uid_r, single_src)
        band_n[b if b >= 0 else 0] = band_n.get(b if b >= 0 else 0, 0) + 1
    sum_w = 0.0
    sum_w2 = 0.0
    for b, n_h in band_n.items():
        n_pop = float(holdout_ctx.band_populations[b]) if 0 <= b < len(holdout_ctx.band_populations) else float(n_h)
        w = max(n_pop, float(n_h)) / float(n_h)
        sum_w += n_h * w
        sum_w2 += n_h * w * w
    return round((sum_w * sum_w) / sum_w2, 2) if sum_w2 > 0 else float(len(holdout_ctx.rows))


def _build_source_alias_map(target_tables: Mapping[str, str]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for alias, tbl in target_tables.items():
        ca = canonical_source_name(alias, lower=True)
        ct = canonical_source_name(tbl, lower=True)
        for cand in (alias, tbl, ca, ct, f"src_{ca}", f"norm_{ca}", f"src_{ct}", f"norm_{ct}"):
            if cand:
                alias_map.setdefault(cand.lower(), alias)
    if len(target_tables) == 1:
        only = next(iter(target_tables))
        alias_map.setdefault("default", only)
        alias_map.setdefault("", only)
    return alias_map


def _normalize_holdout_side(
    raw_uid: str, raw_src: str, alias_map: Mapping[str, str], fallback_alias: str
) -> tuple[str, str]:
    s_low = raw_src.strip().lower()
    cs = canonical_source_name(s_low)
    mapped_src = alias_map.get(s_low) or alias_map.get(cs, fallback_alias or cs or "default")
    u = raw_uid.strip()
    if ":" in u:
        pfx, bare = u.split(":", 1)
        p_low = pfx.strip().lower()
        if p_low in alias_map or canonical_source_name(p_low) in alias_map or p_low == mapped_src.lower():
            return bare, mapped_src
    return u, mapped_src


def _register_holdout_arrow_table(
    con: Any, holdout_ctx: HoldoutEvalContext, target_tables: Mapping[str, str], eff_uid: str, single_src: str | None
) -> tuple[str, set[str]]:
    alias_map = _build_source_alias_map(target_tables)
    fb_alias = next(iter(target_tables)) if len(target_tables) == 1 else "default"
    recs: list[dict[str, Any]] = []
    endpoint_uids: set[str] = set()
    all_pairs = [
        *holdout_ctx.rows,
        *((u_l, u_r, _UNSURE_SCORE_SENTINEL, s_l, s_r) for u_l, u_r, s_l, s_r in holdout_ctx.unsure_rows),
    ]
    for uid_l, uid_r, score, src_l, src_r in all_pairs:
        ul_norm, sl_norm = _normalize_holdout_side(uid_l, src_l, alias_map, fb_alias)
        ur_norm, sr_norm = _normalize_holdout_side(uid_r, src_r, alias_map, fb_alias)
        endpoint_uids.update((ul_norm, ur_norm))
        band_id = _lookup_holdout_band(holdout_ctx.pair_band_ci, src_l, uid_l, src_r, uid_r, single_src)
        recs.append(
            {
                f"{eff_uid}_l": ul_norm,
                "source_dataset_l": sl_norm,
                f"{eff_uid}_r": ur_norm,
                "source_dataset_r": sr_norm,
                "clerical_match_score": float(score),
                "band_id": int(band_id),
            }
        )
    tbl_name = f"_fuse_ho_lbls_{uuid.uuid4().hex[:8]}"
    schema = pa.schema(
        [
            (f"{eff_uid}_l", pa.string()),
            ("source_dataset_l", pa.string()),
            (f"{eff_uid}_r", pa.string()),
            ("source_dataset_r", pa.string()),
            ("clerical_match_score", pa.float64()),
            ("band_id", pa.int32()),
        ]
    )
    con.register(tbl_name, pa.Table.from_pylist(recs, schema=schema))
    return tbl_name, endpoint_uids


def _ensure_population_tf_lookups(
    con: Any, store: ProjectStore, linker: Linker, aligned_tables: Mapping[str, str], tf_sdfs: list[Any]
) -> None:
    cache_dir = None if store.in_memory else store.cache_dir
    tf_sdfs.extend(materialize_tf_tables(con, linker, aligned_tables, cache_dir=cache_dir))


def _create_subset_endpoint_views(
    con: Any,
    aligned_tables: Mapping[str, str],
    eff_uid: str,
    endpoint_uids: set[str],
    temp_views: list[str],
    ep_tbls: list[str],
) -> dict[str, str]:
    tok = uuid.uuid4().hex[:8]
    ep_tbl = f"_fuse_ho_ep_{tok}"
    con.register(ep_tbl, pa.table({"uid": pa.array(sorted(endpoint_uids), type=pa.string())}))
    ep_tbls.append(ep_tbl)
    q_uid = escape_identifier(eff_uid)
    q_ep = escape_identifier(ep_tbl)
    out: dict[str, str] = {}
    for idx, (alias, tbl) in enumerate(aligned_tables.items()):
        vn = f"_fuse_ho_sub_{idx}_{tok}"
        sel = project_select_sql(con, tbl)
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {escape_identifier(vn)} AS {sel} WHERE CAST({q_uid} AS VARCHAR) IN (SELECT uid FROM {q_ep})"  # noqa: S608
        )
        temp_views.append(vn)
        out[alias] = vn
    return out


@contextlib.contextmanager
def _holdout_linker_and_labels(
    con: Any,
    store: ProjectStore,
    settings_dict: dict[str, Any],
    cfg: Mapping[str, Any],
    input_tables: dict[str, str],
    holdout_ctx: HoldoutEvalContext,
    single_src: str | None,
) -> Iterator[tuple[Linker, str]]:
    eff_lt = reconcile_link_type(settings_dict, cfg, len(input_tables))
    use_all = len(input_tables) >= 2 and eff_lt in ("link_only", "link_and_dedupe")
    first_k, first_v = next(iter(input_tables.items()))
    target_tables = input_tables if use_all else {first_k: first_v}
    cfg_uid = str(settings_dict.get("unique_id_column_name") or "").strip()
    eff_uid = (
        cfg_uid
        or (
            preferred_uid_from_cfg(cfg)
            if use_all
            else resolve_unique_id_col(con, first_v, cfg=cfg, source_name=first_k)
        )
        or "unique_id"
    )
    temp_dir = store.project_dir / "temp" if not store.in_memory else Path(tempfile.gettempdir())
    temp_views: list[str] = []
    ep_tbls: list[str] = []
    tf_sdfs: list[Any] = []
    linker: Linker | None = None
    lbl_tbl: str | None = None
    try:
        aligned_tables = prepare_widened_multisource_views(con, target_tables, temp_views, cfg=cfg, uid_col=eff_uid)
        lbl_tbl, endpoint_uids = _register_holdout_arrow_table(con, holdout_ctx, aligned_tables, eff_uid, single_src)
        subset_tables = _create_subset_endpoint_views(con, aligned_tables, eff_uid, endpoint_uids, temp_views, ep_tbls)
        linker = create_splink_linker(
            con=con,
            input_tables=subset_tables,
            settings={**settings_dict, "link_type": eff_lt, "unique_id_column_name": eff_uid},
            temp_dir=temp_dir,
            validate_settings=False,
        )
        _ensure_population_tf_lookups(con, store, linker, aligned_tables, tf_sdfs)
        yield linker, lbl_tbl
    finally:
        for t in (lbl_tbl, *ep_tbls):
            if t is not None:
                with contextlib.suppress(Exception):
                    con.unregister(t)
        if tf_sdfs:
            _sc.drop_sdfs(*tf_sdfs, force=True)
        if linker is not None:
            _sc.drop_sdfs(
                *(getattr(linker, "_input_tables_dict", None) or {}).values(), force=True, evict_linker=linker
            )
            _sc.drop_created_tables(con, linker)
        drop_temp_views(con, temp_views)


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


def _format_holdout_error_pairs(
    err_rows: Sequence[Mapping[str, Any]], threshold_w: float
) -> tuple[list[BenchmarkErrorPair], int]:
    ranked = sorted(err_rows, key=lambda r: abs(float(r.get("match_weight") or 0.0) - threshold_w))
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


def _mw_to_prob(mw: float) -> float:
    val = float(mw)
    if not math.isfinite(val):
        return 0.0
    return 1.0 / (1.0 + math.pow(2.0, -max(-500.0, min(500.0, val))))


def _scored_prob_query(con: Any, scored_src: str) -> str | None:
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    desc_q = f"DESCRIBE {escape_identifier(scored_src.strip(chr(34)))}" if is_tbl else f"DESCRIBE FROM {scored_src}"
    cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(desc_q).fetchall()}
    if "match_probability" in cols:
        return f"SELECT CAST({escape_identifier(cols['match_probability'])} AS DOUBLE) AS match_probability FROM {scored_src}"  # noqa: S608
    if "match_weight" in cols:
        q_mw = escape_identifier(cols["match_weight"])
        return f"SELECT 1.0 / (1.0 + pow(2.0, -CAST({q_mw} AS DOUBLE))) AS match_probability FROM {scored_src}"  # noqa: S608
    return None


def compute_oasis_holdout_metrics(
    con: Any,
    decided_rows: Sequence[Mapping[str, Any]],
    band_populations: Sequence[float],
    threshold_w: float,
    *,
    scored_src: str | None = None,
) -> dict[str, float]:
    """Compute OASIS active-inference metrics for holdout evaluation via DuckDB streaming."""
    if not decided_rows:
        return {}
    thr_p = _mw_to_prob(threshold_w)
    band_n: dict[int, int] = {}
    for r in decided_rows:
        b = int(r.get("band_id", 0))
        band_n[b] = band_n.get(b, 0) + 1
    n_samp = len(decided_rows)
    sample_rows: list[tuple[float, float, float]] = []
    pop_probs: list[float] = []
    for r in decided_rows:
        p = _mw_to_prob(float(r.get("match_weight") or 0.0)) if bool(r.get("found_by_blocking_rules", True)) else 0.0
        y = 1.0 if float(r.get("clerical_match_score") or 0.0) >= 0.5 else 0.0
        b = int(r.get("band_id", 0))
        n_h = band_n.get(b, 1)
        n_pop_h = (
            float(band_populations[b])
            if 0 <= b < len(band_populations) and float(band_populations[b]) > 0.0
            else float(n_h)
        )
        incl_p = min(1.0, n_h / max(n_pop_h, float(n_h)))
        sample_rows.append((p, y, incl_p / n_samp))
        pop_probs.append(p)
    prob_sql: str | None = None
    if scored_src:
        with contextlib.suppress(Exception):
            prob_sql = _scored_prob_query(con, scored_src)
    tmp_tbl: str | None = None
    try:
        if prob_sql is None:
            tmp_tbl = f"_fuse_oasis_ho_{uuid.uuid4().hex[:8]}"
            con.register(tmp_tbl, pa.table({"match_probability": pop_probs}))
            prob_sql = f"SELECT match_probability FROM {escape_identifier(tmp_tbl)}"  # noqa: S608
            sample_rows = [(p, y, 1.0 / n_samp) for p, y, _ in sample_rows]
        res = estimate_active_inference_metrics_duckdb(con, prob_sql, sample_rows, threshold_p=thr_p)
    finally:
        if tmp_tbl is not None:
            with contextlib.suppress(Exception):
                con.unregister(tmp_tbl)
    return {
        "oasis_precision": res["precision"],
        "oasis_recall": res["recall"],
        "oasis_f1": res["f1"],
        "oasis_tp": max(0.0, res["tp"]),
        "oasis_fp": max(0.0, res["fp"]),
        "oasis_fn": max(0.0, res["fn"]),
        "oasis_total_matches": max(0.0, res["total_matches"]),
        "oasis_sample_size": res["sample_size"],
        "oasis_population_size": res["population_size"],
    }


def _eval_from_scored_holdout_rows(
    con: Any,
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
        r for r in scored_rows if r.get("clerical_match_score") is not None and float(r["clerical_match_score"]) >= 0.0
    ]
    unsure_rows = [
        r for r in scored_rows if r.get("clerical_match_score") is None or float(r["clerical_match_score"]) < 0.0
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


def _find_holdout_scored_src(con: Any, store: ProjectStore, mv: ModelVersion | None) -> str | None:
    mv_ver = mv.version if mv is not None else None
    return find_scored_source_for_con(con, store, mv_ver, fallback_any=mv_ver is None, include_pool=True)


def _evaluate_holdout_via_scored(
    con: Any,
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


def _holdout_cache_key(
    store: ProjectStore,
    mv: ModelVersion | None,
    clean_settings: Mapping[str, Any],
    input_tables: Mapping[str, str],
    eff_lt: str,
    holdout_ctx: HoldoutEvalContext,
    *,
    active_bhash: str = "",
) -> tuple[Any, ...]:
    proj_tok = str(store.project_dir.resolve()) if not store.in_memory else f"mem:{id(store)}"
    settings_sig = json.dumps(clean_settings, sort_keys=True, default=str)
    return (
        get_cache_generation(),
        proj_tok,
        mv.version if mv else "",
        active_bhash,
        eff_lt,
        tuple(sorted(input_tables.items())),
        settings_sig,
        holdout_ctx.round_id or holdout_ctx.label_set_id,
        tuple(holdout_ctx.cutpoints),
        bool(holdout_ctx.band_populations),
        tuple(holdout_ctx.rows),
        tuple(holdout_ctx.unsure_rows),
        tuple(sorted(holdout_ctx.pair_band_ci.items())),
    )


def compute_holdout_evaluation(
    con: Any,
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
        scored_src = _find_holdout_scored_src(con, store, mv)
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
                    linker, lbl_tbl, cutpoints=holdout_ctx.cutpoints, require_bands=bool(holdout_ctx.band_populations)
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


def _effective_clerical_lsid(session: Any, mv: ModelVersion | None, label_set_id: str | None) -> str | None:
    if label_set_id is not None:
        return label_set_id
    if mv is not None and mv.label_set_id:
        return mv.label_set_id
    applied = session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))
    return applied.label_set_id if applied and applied.label_set_id else None


def truth_space_from_scored_rows(con: Any, scored_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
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
    con: Any,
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
            scored_rows = score_holdout_labels_with_linker(linker, lbl_tbl, cutpoints=[])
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
    con: Any,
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
    con: Any,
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
