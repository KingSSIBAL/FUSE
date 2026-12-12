"""Four-band stratified holdout sampling and candidate materialization."""

from __future__ import annotations

import contextlib
import logging
import math
import random
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine import sqlutil as su

from .sampling import _pair_excl_sql, _register_pair_table, _source_meta, materialize_round_candidates

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)
HOLDOUT_PAIR_SEP = ":::"


def canonical_holdout_pair_key(src_l: str, uid_l: str, src_r: str, uid_r: str) -> tuple[str, str, str, str, str]:
    s_l = str(src_l or "default")
    u_l = str(uid_l)
    s_r = str(src_r or "default")
    u_r = str(uid_r)
    if (s_l, u_l) <= (s_r, u_r):
        return s_l, u_l, s_r, u_r, f"{s_l}{HOLDOUT_PAIR_SEP}{u_l}{HOLDOUT_PAIR_SEP}{s_r}{HOLDOUT_PAIR_SEP}{u_r}"
    return s_r, u_r, s_l, u_l, f"{s_r}{HOLDOUT_PAIR_SEP}{u_r}{HOLDOUT_PAIR_SEP}{s_l}{HOLDOUT_PAIR_SEP}{u_l}"


def _validate_holdout_params(cutpoints: Sequence[float], n_per_band: int) -> tuple[tuple[float, float, float], int]:
    if len(cutpoints) != 3:
        raise ValueError(f"Expected exactly 3 cutpoints, got {len(cutpoints)}")
    c0, c1, c2 = float(cutpoints[0]), float(cutpoints[1]), float(cutpoints[2])
    if not (math.isfinite(c0) and math.isfinite(c1) and math.isfinite(c2)):
        raise ValueError(f"Cutpoints must be finite floats, got {cutpoints!r}")
    if not (c0 < c1 < c2):
        raise ValueError(f"Cutpoints must be strictly ascending, got {cutpoints!r}")
    limit_k = int(n_per_band)
    if limit_k <= 0:
        raise ValueError(f"n_per_band must be positive, got {limit_k}")
    return (c0, c1, c2), limit_k


def _holdout_endpoint_exprs(
    cols: dict[str, str], side: str, preferred_uid: str | None, def_src_sql: str, *, split_join_key: bool = False
) -> tuple[str, str]:
    id_col = (
        su.resolve_pair_id_col(list(cols.values()), side, preferred_uid=preferred_uid, default=f"unique_id_{side}")
        or f"unique_id_{side}"
    )
    q_id = su.escape_identifier(id_col)
    src_col = cols.get(f"source_dataset_{side}") or cols.get(f"src_{side}")
    if src_col:
        return (
            f"COALESCE(NULLIF(CAST({su.escape_identifier(src_col)} AS VARCHAR), ''), {def_src_sql})",
            f"CAST({q_id} AS VARCHAR)",
        )
    if split_join_key and id_col.lower() == f"join_key_{side}":
        jk = f"CAST({q_id} AS VARCHAR)"
        s_expr = f"CASE WHEN STRPOS({jk}, '-__-') > 0 THEN SPLIT_PART({jk}, '-__-', 1) ELSE {def_src_sql} END"
        u_expr = f"CASE WHEN STRPOS({jk}, '-__-') > 0 THEN SUBSTR({jk}, STRPOS({jk}, '-__-') + 4) ELSE {jk} END"
        return s_expr, u_expr
    return def_src_sql, f"CAST({q_id} AS VARCHAR)"


def _holdout_norm_rel_sql(
    con: Any,
    src: Any,
    *,
    preferred_uid: str | None,
    default_source: str,
    pair_tbl: str | None,
    with_scores: bool,
    split_join_key: bool = False,
) -> tuple[str, dict[str, str]]:
    src_sql, cols, _, _, _, _, mw, mp = _source_meta(con, src, preferred_uid=preferred_uid)
    def_src_sql = su.sql_str(default_source or "default")
    s_l, u_l = _holdout_endpoint_exprs(cols, "l", preferred_uid, def_src_sql, split_join_key=split_join_key)
    s_r, u_r = _holdout_endpoint_exprs(cols, "r", preferred_uid, def_src_sql, split_join_key=split_join_key)
    has_mw = with_scores and mw.lower() in cols
    q_mw = su.escape_identifier(mw)
    mw_expr = f"CAST({q_mw} AS DOUBLE)" if has_mw else "NULL::DOUBLE"
    mp_expr = (
        f"CASE WHEN isfinite(CAST({mp} AS DOUBLE)) THEN CAST({mp} AS DOUBLE) ELSE NULL::DOUBLE END"
        if has_mw
        else "NULL::DOUBLE"
    )
    score_fin = f" AND {q_mw} IS NOT NULL AND isfinite(CAST({q_mw} AS DOUBLE))" if has_mw else ""
    pair_excl = _pair_excl_sql(pair_tbl, u_l, s_l, u_r, s_r)
    return (
        "SELECT hash(canon_src_l, uid_l, canon_src_r, uid_r)::UBIGINT AS pair_id, "  # noqa: S608
        "canon_src_l, uid_l, canon_src_r, uid_r, match_weight, match_probability FROM ("
        "SELECT CASE WHEN is_canon THEN raw_src_l ELSE raw_src_r END AS canon_src_l, "
        "CASE WHEN is_canon THEN raw_uid_l ELSE raw_uid_r END AS uid_l, "
        "CASE WHEN is_canon THEN raw_src_r ELSE raw_src_l END AS canon_src_r, "
        "CASE WHEN is_canon THEN raw_uid_r ELSE raw_uid_l END AS uid_r, "
        "match_weight, match_probability "
        "FROM (SELECT raw_src_l, raw_uid_l, raw_src_r, raw_uid_r, match_weight, match_probability, "
        "(raw_src_l < raw_src_r OR (raw_src_l = raw_src_r AND raw_uid_l <= raw_uid_r)) AS is_canon "
        f"FROM (SELECT {s_l} AS raw_src_l, {u_l} AS raw_uid_l, {s_r} AS raw_src_r, {u_r} AS raw_uid_r, "
        f"{mw_expr} AS match_weight, {mp_expr} AS match_probability FROM {src_sql} "
        f"WHERE ({u_l} != {u_r} OR {s_l} != {s_r}){score_fin}{pair_excl})))"
    ), cols


def _format_band_sample_rows(
    fetched: Sequence[tuple[Any, ...]], band: int, seed: int, *, default_mw: float
) -> list[dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for row in fetched:
        sl, ul, sr, ur, mw, mp = row[:6]
        c_sl, c_ul, c_sr, c_ur, pkey = canonical_holdout_pair_key(str(sl), str(ul), str(sr), str(ur))
        mw_val = float(mw) if (mw is not None and math.isfinite(float(mw))) else float(default_mw)
        mp_val = float(mp) if (mp is not None and math.isfinite(float(mp))) else su.match_weight_to_probability(mw_val)
        by_key.setdefault(
            pkey,
            {
                "canon_src_l": c_sl,
                "uid_l": c_ul,
                "canon_src_r": c_sr,
                "uid_r": c_ur,
                "pair_key": pkey,
                "band": band,
                "match_weight": mw_val,
                "match_probability": mp_val,
            },
        )
    rows = sorted(by_key.values(), key=lambda r: (r["canon_src_l"], r["uid_l"], r["canon_src_r"], r["uid_r"]))
    random.Random(int(seed + band + 1)).shuffle(rows)
    return rows


def _sample_band_rows(
    con: Any, rel_sql: str, band: int, limit_k: int, seed: int, *, default_mw: float
) -> list[dict[str, Any]]:
    s_tok = int(seed + band)
    q = (
        "SELECT canon_src_l, uid_l, canon_src_r, uid_r, match_weight, match_probability "  # noqa: S608
        f"FROM ({rel_sql}) "
        f"ORDER BY hash(hash({s_tok}, canon_src_l, uid_l, canon_src_r, uid_r)) ASC, canon_src_l ASC, uid_l ASC, canon_src_r ASC, uid_r ASC "
        f"LIMIT {int(limit_k)}"
    )
    return _format_band_sample_rows(con.execute(q).fetchall(), band, seed, default_mw=default_mw)


def _sample_band0_count_and_rows(
    con: Any, b0_sql: str, limit_k: int, seed: int, *, default_mw: float
) -> tuple[int, list[dict[str, Any]]]:
    cnt = int((con.execute(f"SELECT COUNT(*) FROM ({b0_sql})").fetchone() or (0,))[0])  # noqa: S608
    if cnt <= 0 or limit_k <= 0:
        return cnt, []
    return cnt, _sample_band_rows(con, b0_sql, 0, limit_k, seed, default_mw=default_mw)


def _interleave_holdout_bands(
    band_samples: list[list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[str], dict[str, int]]:
    ordered: list[dict[str, Any]] = []
    max_len = max((len(rows) for rows in band_samples), default=0)
    for idx in range(max_len):
        for b in range(4):
            if idx < len(band_samples[b]):
                ordered.append(band_samples[b][idx])
    record_ids = [str(p["pair_key"]) for p in ordered]
    pair_band = {str(p["pair_key"]): int(p["band"]) for p in ordered}
    return ordered, record_ids, pair_band


def _band0_rel_sql(
    con: Any,
    blocked_src: Any,
    scored_norm_sql: str,
    q_ho_scored: str,
    c0: float,
    *,
    preferred_uid: str | None,
    default_source: str,
    pair_tbl: str | None,
    split_join_key: bool = False,
) -> str:
    has_blocked = blocked_src is not None and (not isinstance(blocked_src, (list, tuple)) or len(blocked_src) > 0)
    if has_blocked:
        blocked_norm, _ = _holdout_norm_rel_sql(
            con,
            blocked_src,
            preferred_uid=preferred_uid,
            default_source=default_source,
            pair_tbl=pair_tbl,
            with_scores=False,
            split_join_key=split_join_key,
        )
        return (
            "SELECT b.pair_id, ANY_VALUE(b.canon_src_l) AS canon_src_l, ANY_VALUE(b.uid_l) AS uid_l, "  # noqa: S608
            "ANY_VALUE(b.canon_src_r) AS canon_src_r, ANY_VALUE(b.uid_r) AS uid_r, "
            "MAX(b.match_weight) AS match_weight, MAX(b.match_probability) AS match_probability "
            f"FROM ({blocked_norm}) b ANTI JOIN {q_ho_scored} s ON b.pair_id = s.pair_id "
            "GROUP BY b.pair_id"
        )
    return (
        "SELECT b.pair_id, ANY_VALUE(b.canon_src_l) AS canon_src_l, ANY_VALUE(b.uid_l) AS uid_l, "  # noqa: S608
        "ANY_VALUE(b.canon_src_r) AS canon_src_r, ANY_VALUE(b.uid_r) AS uid_r, "
        "MAX(b.match_weight) AS match_weight, MAX(b.match_probability) AS match_probability "
        f"FROM ({scored_norm_sql}) b ANTI JOIN {q_ho_scored} s ON b.pair_id = s.pair_id "
        f"WHERE b.match_weight < {c0} GROUP BY b.pair_id"
    )


def _infer_holdout_multi_source(
    con: Any, q_ho: str, has_src_cols: bool, def_src: str, multi_source: bool | None
) -> bool:
    if multi_source is not None:
        return bool(multi_source)
    if not has_src_cols:
        return False
    rows = con.execute(
        f"SELECT DISTINCT canon_src_l FROM {q_ho} UNION SELECT DISTINCT canon_src_r FROM {q_ho}"  # noqa: S608
    ).fetchall()
    srcs = {su.canonical_source_name(str(r[0])).lower() for r in rows if r and r[0] is not None and str(r[0]).strip()}
    def_canon = su.canonical_source_name(def_src).lower()
    if len(srcs) > 1:
        return True
    if len(srcs) == 1:
        return next(iter(srcs)) != def_canon
    return def_canon == "default"


def sample_holdout_bands(
    con: Any,
    blocked_src: Any,
    scored_src: Any,
    *,
    cutpoints: Sequence[float] = (-4.0, 0.0, 4.0),
    n_per_band: int = 250,
    seed: int = 42,
    seen_pairs: Any = None,
    preferred_uid: str | None = None,
    default_source: str = "default",
    multi_source: bool | None = None,
) -> dict[str, Any]:
    (c0, c1, c2), limit_k = _validate_holdout_params(cutpoints, n_per_band)
    sd = su.resolve_project_seed(override_seed=seed)
    pref_uid, def_src = preferred_uid, default_source
    if scored_src is None:
        raise ValueError("scored_files or scored_pairs source is required for sample_holdout_bands")
    ho_tbl = f"_fuse_ho_scored_{uuid.uuid4().hex[:10]}"
    q_ho = su.escape_identifier(ho_tbl)
    n_h = [0, 0, 0, 0]
    band_samples: list[list[dict[str, Any]]] = [[], [], [], []]
    with _register_pair_table(con, seen_pairs) as pair_tbl:
        scored_norm, scored_cols = _holdout_norm_rel_sql(
            con,
            scored_src,
            preferred_uid=pref_uid,
            default_source=def_src,
            pair_tbl=pair_tbl,
            with_scores=True,
            split_join_key=bool(multi_source),
        )
        has_src_cols = bool(
            (scored_cols.get("source_dataset_l") or scored_cols.get("src_l"))
            and (scored_cols.get("source_dataset_r") or scored_cols.get("src_r"))
        )
        try:
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE {q_ho} AS "  # noqa: S608
                "SELECT pair_id, ANY_VALUE(canon_src_l) AS canon_src_l, ANY_VALUE(uid_l) AS uid_l, "
                "ANY_VALUE(canon_src_r) AS canon_src_r, ANY_VALUE(uid_r) AS uid_r, "
                "MAX(match_weight) AS match_weight, MAX(match_probability) AS match_probability, "
                f"CASE WHEN MAX(match_weight) >= {c2} THEN 3 WHEN MAX(match_weight) >= {c1} THEN 2 ELSE 1 END AS band "
                f"FROM ({scored_norm}) WHERE match_weight >= {c0} GROUP BY pair_id"
            )
            is_multi = _infer_holdout_multi_source(con, q_ho, has_src_cols, def_src, multi_source)
            for b_val, cnt_val in con.execute(f"SELECT band, COUNT(*) FROM {q_ho} GROUP BY band").fetchall():  # noqa: S608
                n_h[int(b_val)] = int(cnt_val)
            for b in (1, 2, 3):
                if n_h[b] > 0:
                    b_sql = f"SELECT canon_src_l, uid_l, canon_src_r, uid_r, match_weight, match_probability FROM {q_ho} WHERE band = {b}"  # noqa: S608
                    band_samples[b] = _sample_band_rows(con, b_sql, b, limit_k, sd, default_mw=c0)
            b0_sql = _band0_rel_sql(
                con,
                blocked_src,
                scored_norm,
                q_ho,
                c0,
                preferred_uid=pref_uid,
                default_source=def_src,
                pair_tbl=pair_tbl,
                split_join_key=is_multi,
            )
            n_h[0], band_samples[0] = _sample_band0_count_and_rows(con, b0_sql, limit_k, sd, default_mw=c0 - 2.0)
        finally:
            su.drop_rel(con, ho_tbl)
    has_blocked = blocked_src is not None and (not isinstance(blocked_src, (list, tuple)) or len(blocked_src) > 0)
    band0_truncated = (not has_blocked) and (n_h[0] == 0)
    if band0_truncated:
        logger.warning(
            "Holdout Band 0 has N_h[0]=0 without blocked_src (likely floored scored_src at >= %s); Band 0 is truncated.",
            c0,
        )
    ordered, record_ids, pair_band = _interleave_holdout_bands(band_samples)
    return {
        "kind": "holdout_4band",
        "cutpoints": [c0, c1, c2],
        "N_h": n_h,
        "n_sampled": [len(rows) for rows in band_samples],
        "pair_band": pair_band,
        "record_ids": record_ids,
        "pairs": ordered,
        "band0_truncated": band0_truncated,
    }


def materialize_holdout_candidates(
    con: Any, pairs: Sequence[Mapping[str, Any]], output_path: Path | str, *, preferred_uid: str | None = None
) -> Path:
    target = Path(output_path).resolve()
    if not pairs:
        return materialize_round_candidates(con, "scored_pairs", [], target, preferred_uid=preferred_uid)
    tmp_tbl = f"_fuse_ho_cands_{uuid.uuid4().hex[:10]}"
    uid_base = (preferred_uid or "unique_id").strip() or "unique_id"
    data: dict[str, Any] = {
        "unique_id_l": pa.array([str(p["uid_l"]) for p in pairs], type=pa.string()),
        "source_dataset_l": pa.array([str(p["canon_src_l"]) for p in pairs], type=pa.string()),
        "unique_id_r": pa.array([str(p["uid_r"]) for p in pairs], type=pa.string()),
        "source_dataset_r": pa.array([str(p["canon_src_r"]) for p in pairs], type=pa.string()),
        "match_weight": pa.array([float(p.get("match_weight", -6.0)) for p in pairs], type=pa.float64()),
        "match_probability": pa.array([float(p.get("match_probability", 0.01)) for p in pairs], type=pa.float64()),
    }
    if uid_base.lower() != "unique_id":
        data[f"{uid_base}_l"] = data["unique_id_l"]
        data[f"{uid_base}_r"] = data["unique_id_r"]
    anchors = list(
        dict.fromkeys(
            f"{p['canon_src_l']}:{p['uid_l']}" if str(p["canon_src_l"]) != "default" else str(p["uid_l"]) for p in pairs
        )
    )
    con.register(tmp_tbl, pa.table(data))
    try:
        return materialize_round_candidates(
            con, tmp_tbl, anchors, target, min_weight=-1e9, top_k=max(50, len(pairs)), preferred_uid=preferred_uid
        )
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tmp_tbl)
