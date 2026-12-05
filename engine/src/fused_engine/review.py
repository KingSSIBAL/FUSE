"""Active-learning review queue sampler (P-17), 4-band holdout sampler, and candidate pre-materializer (P-05)."""

from __future__ import annotations

import contextlib
import math
import random
import re
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pyarrow as pa

from fused_engine import sqlutil as su

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence


def _valid_pq_list(paths: Iterable[Any]) -> list[Path]:
    return [q.resolve() for raw in paths if (q := Path(raw)).is_file() and su.is_valid_parquet(q)]


def _resolve_review_src_sql(src: Any) -> str:
    if isinstance(src, (list, tuple)):
        if not (ps := _valid_pq_list(src)):
            raise ValueError("No valid Parquet files found in sequence")
        return f"read_parquet([{', '.join(su.sql_str(p) for p in ps)}], union_by_name=true)"
    s, p = str(src), Path(str(src))
    if p.is_dir():
        if not (fs := sorted(_valid_pq_list(p.glob("**/*.parquet")))):
            raise ValueError(f"No Parquet files found in directory '{p}'")
        return f"read_parquet([{', '.join(su.sql_str(f) for f in fs)}], union_by_name=true)"
    if s.endswith(".parquet") or p.is_file():
        return f"read_parquet({su.sql_str(p.resolve())})"
    return su.escape_identifier(s)


def _source_meta(con: Any, src: Any, *, preferred_uid: str | None = None) -> tuple[str, dict[str, str], str, str, str, str, str, str]:
    src_sql = _resolve_review_src_sql(src)
    cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE (FROM {src_sql})").fetchall()}
    col_names = list(cols.values())
    uid_l = su.resolve_pair_id_col(col_names, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    uid_r = su.resolve_pair_id_col(col_names, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    src_l = f"COALESCE(CAST({su.escape_identifier(cols['source_dataset_l'])} AS VARCHAR), 'default')" if "source_dataset_l" in cols else "'default'"
    src_r = f"COALESCE(CAST({su.escape_identifier(cols['source_dataset_r'])} AS VARCHAR), 'default')" if "source_dataset_r" in cols else "'default'"
    mw = cols.get("match_weight", "match_weight")
    q_mw = su.escape_identifier(mw)
    mp = f"COALESCE({su.escape_identifier(cols['match_probability'])}, 1.0 / (1.0 + pow(2.0, -{q_mw})))" if "match_probability" in cols else f"1.0 / (1.0 + pow(2.0, -{q_mw}))"
    return src_sql, cols, uid_l, uid_r, src_l, src_r, mw, mp


def _norm_src_prefix(val: str) -> str:
    return re.sub(r"^(?:norm_|src_)", "", val.strip(), flags=re.IGNORECASE).lower()


@contextmanager
def _register_uid_table(con: Any, uids: Any) -> Iterator[tuple[str | None, bool, bool]]:
    if not uids:
        yield None, False, False
        return
    entries: list[tuple[str, str, bool]] = []
    seen: set[tuple[str, str, bool]] = set()
    for u in uids:
        if isinstance(u, (tuple, list)) and len(u) == 2:
            s_raw, u_raw = str(u[0]), str(u[1])
            s_norm = _norm_src_prefix(s_raw)
            key = (f"{s_norm}:{u_raw}", u_raw if s_norm == "default" else f"{s_raw}:{u_raw}", True)
        else:
            s = str(u)
            if ":" in s:
                pfx, rest = s.split(":", 1)
                key = (f"{_norm_src_prefix(pfx)}:{rest}", s, True)
            else:
                key = (s, s, False)
        if key not in seen:
            seen.add(key)
            entries.append(key)
    if not entries:
        yield None, False, False
        return
    toks, raw_toks, is_comp = [e[0] for e in entries], [e[1] for e in entries], [e[2] for e in entries]
    tbl_name = f"_fuse_uids_{uuid.uuid4().hex[:12]}"
    con.register(tbl_name, pa.table({"tok": pa.array(toks, type=pa.string()), "raw_tok": pa.array(raw_toks, type=pa.string()), "is_comp": pa.array(is_comp, type=pa.bool_())}))
    try:
        yield tbl_name, not all(is_comp), any(is_comp)
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tbl_name)


def _uid_cond(uid_meta: tuple[str | None, bool, bool], uid_expr: str, src_expr: str, *, negate: bool = False) -> tuple[str, bool]:
    tbl_name, has_plain, has_comp = uid_meta
    if tbl_name is None:
        return ("" if negate else "FALSE"), False
    q_tbl = su.escape_identifier(tbl_name)
    plain_sub, comp_sub, raw_comp_sub = f"SELECT tok FROM {q_tbl} WHERE NOT is_comp", f"SELECT tok FROM {q_tbl} WHERE is_comp", f"SELECT raw_tok FROM {q_tbl} WHERE is_comp"  # noqa: S608
    src_is_default = src_expr.strip() == "'default'"
    src_norm = "'default'" if src_is_default else f"regexp_replace(LOWER(COALESCE(CAST({src_expr} AS VARCHAR), 'default')), '^(norm_|src_)', '')"
    op = "NOT IN" if negate else "IN"
    cs: list[str] = [f"{uid_expr} {op} ({plain_sub})"] if has_plain else []
    if has_comp:
        cs.append(f"({uid_expr} {op} ({raw_comp_sub}) {'AND' if negate else 'OR'} ({src_norm} || ':' || {uid_expr}) {op} ({comp_sub}))")
    if negate:
        return ("WHERE " + " AND ".join(cs) if cs else ""), has_comp
    return ("(" + " OR ".join(cs) + ")" if cs else "FALSE"), has_comp


@contextmanager
def _register_pair_table(con: Any, seen_pairs: Any) -> Iterator[str | None]:
    if not seen_pairs:
        yield None
        return
    rows: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for p in seen_pairs:
        if isinstance(p, (tuple, list)) and len(p) == 4:
            s1, u1, s2, u2 = _norm_src_prefix(str(p[0] or "default")) or "default", str(p[1]), _norm_src_prefix(str(p[2] or "default")) or "default", str(p[3])
            key = (s1, u1, s2, u2) if (s1, u1) <= (s2, u2) else (s2, u2, s1, u1)
            if key not in seen:
                seen.add(key)
                rows.append(key)
    if not rows:
        yield None
        return
    tbl = f"_fuse_pairs_{uuid.uuid4().hex[:12]}"
    con.register(tbl, pa.table({k: pa.array([r[i] for r in rows], type=pa.string()) for i, k in enumerate(("s1", "u1", "s2", "u2"))}))
    try:
        yield tbl
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tbl)


def _pair_excl_sql(pair_tbl: str | None, uid_l_expr: str, src_l_expr: str, uid_r_expr: str, src_r_expr: str) -> str:
    if pair_tbl is None:
        return ""
    q_tbl = su.escape_identifier(pair_tbl)
    ns_l = "'default'" if src_l_expr.strip() == "'default'" else f"regexp_replace(LOWER({src_l_expr}), '^(norm_|src_)', '')"
    ns_r = "'default'" if src_r_expr.strip() == "'default'" else f"regexp_replace(LOWER({src_r_expr}), '^(norm_|src_)', '')"
    m1 = f"({uid_l_expr} = p.u1 AND {uid_r_expr} = p.u2 AND (p.s1 = 'default' OR {ns_l} = 'default' OR {ns_l} = p.s1) AND (p.s2 = 'default' OR {ns_r} = 'default' OR {ns_r} = p.s2))"
    m2 = f"({uid_l_expr} = p.u2 AND {uid_r_expr} = p.u1 AND (p.s2 = 'default' OR {ns_l} = 'default' OR {ns_l} = p.s2) AND (p.s1 = 'default' OR {ns_r} = 'default' OR {ns_r} = p.s1))"
    return f" AND NOT EXISTS (SELECT 1 FROM {q_tbl} p WHERE {m1} OR {m2})"  # noqa: S608


def apportion_batch_quotas(batch_size: int, mix_uncertain: float, mix_random: float, mix_suspicious: float) -> tuple[tuple[int, int, int], tuple[float, float, float]]:
    w0 = max(0.0, float(mix_uncertain))
    w1 = max(0.0, float(mix_random))
    w2 = max(0.0, float(mix_suspicious))
    tot = w0 + w1 + w2
    ws = (w0 / tot, w1 / tot, w2 / tot) if tot > 0.0 else (1.0, 0.0, 0.0)
    floors = [math.floor(batch_size * ws[0]), math.floor(batch_size * ws[1]), math.floor(batch_size * ws[2])]
    rem = batch_size - (floors[0] + floors[1] + floors[2])
    order = sorted((i for i in (0, 1, 2) if ws[i] > 0.0), key=lambda i: (-(batch_size * ws[i] - floors[i]), i))
    for idx in order[:rem]:
        floors[idx] += 1
    return (floors[0], floors[1], floors[2]), ws


def _non_susp_stratum_sql(n_unc: int, n_str: int, n_sus: int, w_unc: float, w_str: float) -> str:
    if w_unc <= 0.0:
        return "'stratified'"
    if w_str <= 0.0:
        return "'uncertain'"
    unc_share = w_unc / (w_unc + w_str)
    eff_unc = f"GREATEST({n_unc}, LEAST(cnt_ns - {n_str}, {n_unc} + CAST(CEIL(GREATEST(0, {n_sus} - cnt_sus) * {unc_share}) AS BIGINT)))"
    return f"CASE WHEN ns_rn <= {eff_unc} THEN 'uncertain' ELSE 'stratified' END"


def _build_review_batch_sql(
    src_sql: str,
    q_uid_l: str,
    q_uid_r: str,
    src_l: str,
    src_r: str,
    q_mw: str,
    mp: str,
    seen_sql: str,
    susp_sql: str,
    pair_sql: str,
    quotas: tuple[int, int, int],
    weights: tuple[float, float, float],
    *,
    batch_size: int,
    th: float,
    sd: int,
    dedup_pairs: bool,
) -> str:
    n_unc, n_str, n_sus = quotas
    w_unc, w_str, w_sus = weights
    eff_susp = susp_sql if w_sus > 0.0 else "FALSE"
    ns_stratum = _non_susp_stratum_sql(n_unc, n_str, n_sus, w_unc, w_str)
    c_list = "unique_id, source_dataset, best_candidate_id, best_candidate_src, match_weight, match_probability, dist_to_thresh, stratum, priority_metric"
    q_pred = f"(stratum = 'uncertain' AND srn <= {n_unc}) OR (stratum = 'stratified' AND srn <= {n_str}) OR (stratum = 'suspicious' AND srn <= {n_sus})"
    sq_expr = f"CASE stratum WHEN 'uncertain' THEN {max(1e-6, batch_size * w_unc)} WHEN 'stratified' THEN {max(1e-6, batch_size * w_str)} ELSE {max(1e-6, batch_size * w_sus)} END"
    pos_clauses = [f"stratum = {su.sql_str(nm)}" for nm, w in (("uncertain", w_unc), ("stratified", w_str), ("suspicious", w_sus)) if w > 0.0]
    pos_pred = " OR ".join(pos_clauses) if pos_clauses else "TRUE"
    ord_cond = "(ns_a < ns_b OR (ns_a = ns_b AND unique_id <= best_candidate_id))"
    mirror_sql = (
        ""
        if dedup_pairs
        else (
            " UNION ALL SELECT unique_id, source_dataset, best_candidate_id, best_candidate_src, "  # noqa: S608
            "match_weight, match_probability, dist_to_thresh, "
            "CASE WHEN is_susp THEN 'suspicious' ELSE 'uncertain' END AS stratum, dist_to_thresh AS priority_metric, "
            f"ROW_NUMBER() OVER (ORDER BY dist_to_thresh ASC, hash(source_dataset, unique_id, {sd}) ASC) AS srn, "
            "1.0 AS sq, 3 AS fb FROM pair_ranked WHERE pair_rn > 1"
        )
    )
    return f"""
        WITH pair_base AS (
            SELECT CAST({q_uid_l} AS VARCHAR) AS uid_l, {src_l} AS src_l,
                   CAST({q_uid_r} AS VARCHAR) AS uid_r, {src_r} AS src_r,
                   COALESCE(CAST({q_mw} AS DOUBLE), 0.0) AS match_weight,
                   CAST({mp} AS DOUBLE) AS match_probability
            FROM {src_sql}
            WHERE (CAST({q_uid_l} AS VARCHAR) != CAST({q_uid_r} AS VARCHAR) OR {src_l} != {src_r}){pair_sql}
        ),
        record_candidates AS (
            SELECT uid_l AS unique_id, src_l AS source_dataset, uid_r AS best_candidate_id,
                   src_r AS best_candidate_src, match_weight, match_probability,
                   ABS(match_weight - {th}) AS dist_to_thresh FROM pair_base
            UNION ALL
            SELECT uid_r AS unique_id, src_r AS source_dataset, uid_l AS best_candidate_id,
                   src_l AS best_candidate_src, match_weight, match_probability,
                   ABS(match_weight - {th}) AS dist_to_thresh FROM pair_base
        ),
        record_best AS (
            SELECT unique_id, source_dataset, best_candidate_id, best_candidate_src,
                   match_weight, match_probability, dist_to_thresh,
                   ({eff_susp}) AS is_susp,
                   regexp_replace(LOWER(source_dataset), '^(?:norm_|src_|input_)+', '') AS ns_a,
                   regexp_replace(LOWER(best_candidate_src), '^(?:norm_|src_|input_)+', '') AS ns_b
            FROM record_candidates {seen_sql}
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY source_dataset, unique_id
                ORDER BY CASE WHEN ({eff_susp}) AND match_weight >= {th} THEN 0 ELSE 1 END ASC,
                         CASE WHEN ({eff_susp}) AND match_weight >= {th} THEN -(match_weight - {th}) ELSE dist_to_thresh END ASC,
                         hash(source_dataset, unique_id, best_candidate_src, best_candidate_id, {sd}) ASC
            ) = 1
        ),
        pair_ranked AS (
            SELECT unique_id, source_dataset, best_candidate_id, best_candidate_src,
                   match_weight, match_probability, dist_to_thresh, is_susp,
                   ROW_NUMBER() OVER (
                       PARTITION BY CASE WHEN {ord_cond} THEN ns_a ELSE ns_b END,
                                    CASE WHEN {ord_cond} THEN unique_id ELSE best_candidate_id END,
                                    CASE WHEN {ord_cond} THEN ns_b ELSE ns_a END,
                                    CASE WHEN {ord_cond} THEN best_candidate_id ELSE unique_id END
                       ORDER BY CASE WHEN is_susp THEN 0 ELSE 1 END ASC,
                                dist_to_thresh ASC,
                                hash(source_dataset, unique_id, {sd}) ASC
                   ) AS pair_rn
            FROM record_best
        ),
        primary_pairs AS (
            SELECT unique_id, source_dataset, best_candidate_id, best_candidate_src,
                   match_weight, match_probability, dist_to_thresh, is_susp,
                   COUNT(*) FILTER (WHERE NOT is_susp) OVER () AS cnt_ns,
                   COUNT(*) FILTER (WHERE is_susp) OVER () AS cnt_sus,
                   ROW_NUMBER() OVER (
                       PARTITION BY is_susp
                       ORDER BY dist_to_thresh ASC, hash(source_dataset, unique_id, {sd}) ASC
                   ) AS ns_rn
            FROM pair_ranked WHERE pair_rn = 1
        ),
        dedup_records AS (
            SELECT unique_id, source_dataset, best_candidate_id, best_candidate_src,
                   match_weight, match_probability, dist_to_thresh,
                   CASE WHEN is_susp THEN 'suspicious' ELSE {ns_stratum} END AS stratum,
                   CASE WHEN is_susp THEN (CASE WHEN match_weight >= {th} THEN -(match_weight - {th}) ELSE dist_to_thresh END)
                        WHEN ({ns_stratum}) = 'uncertain' THEN dist_to_thresh
                        ELSE CAST(ABS(hash(source_dataset, unique_id, {sd}) % 1000) AS DOUBLE) END AS priority_metric
            FROM primary_pairs
        ),
        band_ranked AS (
            SELECT {c_list}, ROW_NUMBER() OVER (
                PARTITION BY stratum,
                    CASE WHEN stratum = 'stratified' THEN CAST(FLOOR(match_weight) AS BIGINT) ELSE 0 END
                ORDER BY priority_metric ASC, hash(source_dataset, unique_id, {sd}) ASC
            ) AS brn FROM dedup_records
        ),
        ranked_strata AS (
            SELECT {c_list}, ROW_NUMBER() OVER (
                PARTITION BY stratum
                ORDER BY CASE WHEN stratum = 'stratified' THEN brn ELSE 0 END ASC,
                         priority_metric ASC, hash(source_dataset, unique_id, {sd}) ASC
            ) AS srn FROM band_ranked
        ),
        quota_selected AS (
            SELECT {c_list}, srn, {sq_expr} AS sq, 0 AS fb FROM ranked_strata WHERE {q_pred}
            UNION ALL
            SELECT {c_list}, srn, {sq_expr} AS sq, 1 AS fb FROM ranked_strata WHERE NOT ({q_pred}) AND ({pos_pred})
            UNION ALL
            SELECT {c_list}, srn, 1.0 AS sq, 2 AS fb FROM ranked_strata WHERE NOT ({q_pred}) AND NOT ({pos_pred}){mirror_sql}
        )
        SELECT unique_id, source_dataset, best_candidate_id, best_candidate_src,
               match_weight, match_probability, stratum
        FROM quota_selected
        ORDER BY fb ASC, (CAST(srn AS DOUBLE) - 0.5) / sq ASC, dist_to_thresh ASC, hash(source_dataset, unique_id, {sd}) ASC
        LIMIT {int(batch_size)}
    """  # noqa: S608


def sample_review_batch_cte(
    con: Any,
    pool_table_or_path: Any,
    *,
    batch_size: int = 10,
    threshold_weight: float = 0.0,
    seed: int = 42,
    seen_uids: Any = None,
    seen_pairs: Any = None,
    suspicious_uids: Any = None,
    mix_uncertain: float = 0.70,
    mix_random: float = 0.20,
    mix_suspicious: float = 0.10,
    preferred_uid: str | None = None,
    dedup_pairs: bool = False,
) -> list[dict[str, Any]]:
    if batch_size <= 0:
        return []
    quotas, weights = apportion_batch_quotas(batch_size, mix_uncertain, mix_random, mix_suspicious)
    src_sql, _, uid_l, uid_r, src_l, src_r, mw, mp = _source_meta(con, pool_table_or_path, preferred_uid=preferred_uid)
    q_uid_l = su.escape_identifier(uid_l)
    q_uid_r = su.escape_identifier(uid_r)
    q_mw = su.escape_identifier(mw)
    with _register_uid_table(con, seen_uids) as seen_meta, _register_uid_table(con, suspicious_uids) as susp_meta, _register_pair_table(con, seen_pairs) as pair_tbl:
        seen_sql, _ = _uid_cond(seen_meta, "unique_id", "source_dataset", negate=True)
        susp_sql, _ = _uid_cond(susp_meta, "unique_id", "source_dataset")
        pair_sql = _pair_excl_sql(pair_tbl, f"CAST({q_uid_l} AS VARCHAR)", src_l, f"CAST({q_uid_r} AS VARCHAR)", src_r)
        sql = _build_review_batch_sql(src_sql, q_uid_l, q_uid_r, src_l, src_r, q_mw, mp, seen_sql, susp_sql, pair_sql, quotas, weights, batch_size=batch_size, th=float(threshold_weight), sd=int(seed), dedup_pairs=dedup_pairs)
        return cast("list[dict[str, Any]]", con.sql(sql).to_arrow_table().to_pylist())


def _min_weight_filter_sql(q_mw: str, min_weight: float | None) -> str:
    mw_val = float(min_weight) if min_weight is not None and not math.isnan(min_weight) else -4.0
    if math.isinf(mw_val):
        return "" if mw_val < 0.0 else " AND FALSE"
    return f" AND CAST({q_mw} AS DOUBLE) >= {mw_val}"


def materialize_round_candidates(con: Any, scored_dir_or_table: Any, sampled_uids: Any, output_path: Path | str, *, min_weight: float | None = -4.0, top_k: int = 50, preferred_uid: str | None = None) -> Path:
    target = Path(output_path).resolve()
    if not sampled_uids:
        q_empty = "SELECT CAST('' AS VARCHAR) AS anchor_uid, CAST('' AS VARCHAR) AS unique_id_l, CAST('' AS VARCHAR) AS unique_id_r, CAST(0.0 AS DOUBLE) AS match_weight, CAST(0.0 AS DOUBLE) AS match_probability WHERE 1=0"
        su.copy_parquet_atomic(con, q_empty, target)
        return target
    src_sql, cols, uid_l, uid_r, src_l, src_r, mw, _ = _source_meta(con, scored_dir_or_table, preferred_uid=preferred_uid)
    q_uid_l, q_uid_r, q_mw = su.escape_identifier(uid_l), su.escape_identifier(uid_r), su.escape_identifier(mw)
    ul, ur = f"CAST({q_uid_l} AS VARCHAR)", f"CAST({q_uid_r} AS VARCHAR)"
    skip = {"anchor_uid", "anchor_src", "__fuse_cand_src", "__fuse_cand_uid"}
    kept = [su.escape_identifier(c) for c in cols.values() if c.lower() not in skip]
    ext_u = ([f'{ul} AS "unique_id_l"'] if "unique_id_l" not in cols else []) + ([f'{ur} AS "unique_id_r"'] if "unique_id_r" not in cols else [])
    ext_f = (['"unique_id_l"'] if "unique_id_l" not in cols else []) + (['"unique_id_r"'] if "unique_id_r" not in cols else [])
    u_proj = ", ".join(kept + ext_u)
    f_proj = ", ".join(["anchor_uid", *kept, *ext_f])
    mw_pred = _min_weight_filter_sql(q_mw, min_weight)
    ord_sql = f"{q_mw} DESC, __fuse_cand_src ASC, __fuse_cand_uid ASC, {ul} ASC, {ur} ASC"
    with _register_uid_table(con, sampled_uids) as samp_meta:
        l_cond, comp = _uid_cond(samp_meta, ul, src_l)
        r_cond, _ = _uid_cond(samp_meta, ur, src_r)
        sl_c = f"regexp_replace({src_l}, '^(?:norm_|src_)', '', 'i')"
        sr_c = f"regexp_replace({src_r}, '^(?:norm_|src_)', '', 'i')"
        al = (ul if src_l == "'default'" else f"CASE WHEN {src_l} = 'default' THEN {ul} ELSE ({sl_c} || ':' || {ul}) END") if comp else ul
        ar = (ur if src_r == "'default'" else f"CASE WHEN {src_r} = 'default' THEN {ur} ELSE ({sr_c} || ':' || {ur}) END") if comp else ur
        q = f"""
            WITH union_sides AS (
                SELECT {al} AS anchor_uid, {src_r} AS __fuse_cand_src, {ur} AS __fuse_cand_uid, {u_proj}
                FROM {src_sql} WHERE {l_cond}{mw_pred}
                UNION ALL
                SELECT {ar} AS anchor_uid, {src_l} AS __fuse_cand_src, {ul} AS __fuse_cand_uid, {u_proj}
                FROM {src_sql} WHERE {r_cond}{mw_pred}
            )
            SELECT {f_proj} FROM union_sides
            QUALIFY ROW_NUMBER() OVER (PARTITION BY anchor_uid ORDER BY {ord_sql}) <= {int(top_k)}
            ORDER BY anchor_uid, {ord_sql}
        """  # noqa: S608
        su.copy_parquet_atomic(con, q, target)
    return target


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


def _holdout_endpoint_exprs(cols: dict[str, str], side: str, preferred_uid: str | None, def_src_sql: str, *, split_join_key: bool = False) -> tuple[str, str]:
    id_col = su.resolve_pair_id_col(list(cols.values()), side, preferred_uid=preferred_uid, default=f"unique_id_{side}") or f"unique_id_{side}"
    q_id = su.escape_identifier(id_col)
    src_col = cols.get(f"source_dataset_{side}") or cols.get(f"src_{side}")
    if src_col:
        return f"COALESCE(NULLIF(CAST({su.escape_identifier(src_col)} AS VARCHAR), ''), {def_src_sql})", f"CAST({q_id} AS VARCHAR)"
    if split_join_key and id_col.lower() == f"join_key_{side}":
        jk = f"CAST({q_id} AS VARCHAR)"
        s_expr = f"CASE WHEN STRPOS({jk}, '-__-') > 0 THEN SPLIT_PART({jk}, '-__-', 1) ELSE {def_src_sql} END"
        u_expr = f"CASE WHEN STRPOS({jk}, '-__-') > 0 THEN SUBSTR({jk}, STRPOS({jk}, '-__-') + 4) ELSE {jk} END"
        return s_expr, u_expr
    return def_src_sql, f"CAST({q_id} AS VARCHAR)"


def _holdout_norm_rel_sql(con: Any, src: Any, *, preferred_uid: str | None, default_source: str, pair_tbl: str | None, with_scores: bool, split_join_key: bool = False) -> tuple[str, dict[str, str]]:
    src_sql, cols, _, _, _, _, mw, mp = _source_meta(con, src, preferred_uid=preferred_uid)
    def_src_sql = su.sql_str(default_source or "default")
    s_l, u_l = _holdout_endpoint_exprs(cols, "l", preferred_uid, def_src_sql, split_join_key=split_join_key)
    s_r, u_r = _holdout_endpoint_exprs(cols, "r", preferred_uid, def_src_sql, split_join_key=split_join_key)
    mw_expr = f"COALESCE(CAST({su.escape_identifier(mw)} AS DOUBLE), 0.0)" if with_scores and mw.lower() in cols else "NULL::DOUBLE"
    mp_expr = f"CAST({mp} AS DOUBLE)" if with_scores and mw.lower() in cols else "NULL::DOUBLE"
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
        f"WHERE ({u_l} != {u_r} OR {s_l} != {s_r}){pair_excl})))"
    ), cols


def _format_band_sample_rows(fetched: Sequence[tuple[Any, ...]], band: int, seed: int, *, default_mw: float) -> list[dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for row in fetched:
        sl, ul, sr, ur, mw, mp = row[:6]
        c_sl, c_ul, c_sr, c_ur, pkey = canonical_holdout_pair_key(str(sl), str(ul), str(sr), str(ur))
        mw_val = float(mw) if mw is not None else float(default_mw)
        mp_val = float(mp) if mp is not None else (1.0 / (1.0 + math.pow(2.0, -mw_val)))
        by_key.setdefault(pkey, {"canon_src_l": c_sl, "uid_l": c_ul, "canon_src_r": c_sr, "uid_r": c_ur, "pair_key": pkey, "band": band, "match_weight": mw_val, "match_probability": mp_val})
    rows = sorted(by_key.values(), key=lambda r: (r["canon_src_l"], r["uid_l"], r["canon_src_r"], r["uid_r"]))
    random.Random(int(seed + band + 1)).shuffle(rows)
    return rows


def _sample_band_rows(con: Any, rel_sql: str, band: int, limit_k: int, seed: int, *, default_mw: float) -> list[dict[str, Any]]:
    s_tok = int(seed + band)
    q = (
        "SELECT canon_src_l, uid_l, canon_src_r, uid_r, match_weight, match_probability "  # noqa: S608
        f"FROM ({rel_sql}) "
        f"ORDER BY hash(hash({s_tok}, canon_src_l, uid_l, canon_src_r, uid_r)) ASC, canon_src_l ASC, uid_l ASC, canon_src_r ASC, uid_r ASC "
        f"LIMIT {int(limit_k)}"
    )
    return _format_band_sample_rows(con.execute(q).fetchall(), band, seed, default_mw=default_mw)


def _sample_band0_count_and_rows(con: Any, b0_sql: str, limit_k: int, seed: int, *, default_mw: float) -> tuple[int, list[dict[str, Any]]]:
    cnt = int((con.execute(f"SELECT COUNT(*) FROM ({b0_sql})").fetchone() or (0,))[0])  # noqa: S608
    if cnt <= 0 or limit_k <= 0:
        return cnt, []
    return cnt, _sample_band_rows(con, b0_sql, 0, limit_k, seed, default_mw=default_mw)


def _interleave_holdout_bands(band_samples: list[list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], list[str], dict[str, int]]:
    ordered: list[dict[str, Any]] = []
    max_len = max((len(rows) for rows in band_samples), default=0)
    for idx in range(max_len):
        for b in range(4):
            if idx < len(band_samples[b]):
                ordered.append(band_samples[b][idx])
    record_ids = [str(p["pair_key"]) for p in ordered]
    pair_band = {str(p["pair_key"]): int(p["band"]) for p in ordered}
    return ordered, record_ids, pair_band


def _band0_rel_sql(con: Any, blocked_src: Any, scored_norm_sql: str, q_ho_scored: str, c0: float, *, preferred_uid: str | None, default_source: str, pair_tbl: str | None, split_join_key: bool = False) -> str:
    has_blocked = blocked_src is not None and (not isinstance(blocked_src, (list, tuple)) or len(blocked_src) > 0)
    if has_blocked:
        blocked_norm, _ = _holdout_norm_rel_sql(con, blocked_src, preferred_uid=preferred_uid, default_source=default_source, pair_tbl=pair_tbl, with_scores=False, split_join_key=split_join_key)
        return (
            "SELECT b.pair_id, ANY_VALUE(b.canon_src_l) AS canon_src_l, ANY_VALUE(b.uid_l) AS uid_l, "  # noqa: S608
            "ANY_VALUE(b.canon_src_r) AS canon_src_r, ANY_VALUE(b.uid_r) AS uid_r, "
            "MAX(b.match_weight) AS match_weight, MAX(b.match_probability) AS match_probability "
            f"FROM ({blocked_norm}) b ANTI JOIN {q_ho_scored} s ON b.pair_id = s.pair_id "
            "GROUP BY b.pair_id"
        )
    return (
        "SELECT pair_id, ANY_VALUE(canon_src_l) AS canon_src_l, ANY_VALUE(uid_l) AS uid_l, "  # noqa: S608
        "ANY_VALUE(canon_src_r) AS canon_src_r, ANY_VALUE(uid_r) AS uid_r, "
        "MAX(match_weight) AS match_weight, MAX(match_probability) AS match_probability "
        f"FROM ({scored_norm_sql}) WHERE match_weight < {c0} GROUP BY pair_id"
    )


def _infer_holdout_multi_source(con: Any, q_ho: str, has_src_cols: bool, def_src: str, multi_source: bool | None) -> bool:
    if multi_source is not None:
        return bool(multi_source)
    if not has_src_cols:
        return False
    rows = con.execute(f"SELECT DISTINCT canon_src_l FROM {q_ho} UNION SELECT DISTINCT canon_src_r FROM {q_ho}").fetchall()  # noqa: S608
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
        scored_norm, scored_cols = _holdout_norm_rel_sql(con, scored_src, preferred_uid=pref_uid, default_source=def_src, pair_tbl=pair_tbl, with_scores=True, split_join_key=bool(multi_source))
        has_src_cols = bool((scored_cols.get("source_dataset_l") or scored_cols.get("src_l")) and (scored_cols.get("source_dataset_r") or scored_cols.get("src_r")))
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
            b0_sql = _band0_rel_sql(con, blocked_src, scored_norm, q_ho, c0, preferred_uid=pref_uid, default_source=def_src, pair_tbl=pair_tbl, split_join_key=is_multi)
            n_h[0], band_samples[0] = _sample_band0_count_and_rows(con, b0_sql, limit_k, sd, default_mw=c0 - 2.0)
        finally:
            su.drop_rel(con, ho_tbl)
    ordered, record_ids, pair_band = _interleave_holdout_bands(band_samples)
    return {"kind": "holdout_4band", "cutpoints": [c0, c1, c2], "N_h": n_h, "n_sampled": [len(rows) for rows in band_samples], "pair_band": pair_band, "record_ids": record_ids, "pairs": ordered}


def materialize_holdout_candidates(con: Any, pairs: Sequence[Mapping[str, Any]], output_path: Path | str, *, preferred_uid: str | None = None) -> Path:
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
    anchors = list(dict.fromkeys(f"{p['canon_src_l']}:{p['uid_l']}" if str(p["canon_src_l"]) != "default" else str(p["uid_l"]) for p in pairs))
    con.register(tmp_tbl, pa.table(data))
    try:
        return materialize_round_candidates(con, tmp_tbl, anchors, target, min_weight=-1e9, top_k=max(50, len(pairs)), preferred_uid=preferred_uid)
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tmp_tbl)


def _finite_float(val: object, name: str = "value") -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Invalid non-real {name}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Invalid non-finite {name}")
    return f


def _non_bool_int(val: object, name: str = "value") -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Invalid non-integer {name}")
    return val


def _clip_prob(p: float, eps: float = 1e-6) -> float:
    pf = _finite_float(p, "probability")
    ef = _finite_float(eps, "eps")
    if not (0.0 < ef < 0.5):
        raise ValueError("Invalid eps outside (0, 0.5)")
    return min(1.0 - ef, max(ef, pf))


def _sigmoid(z: float) -> float:
    zf = _finite_float(z, "z")
    if zf >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(zf, 500.0)))
    ez = math.exp(max(zf, -500.0))
    return ez / (1.0 + ez)


def _oasis_f1_baseline(probs: Sequence[float], thr: float) -> float:
    e_tp = sum_yh = sum_p = 0.0
    for raw_p in probs:
        p = min(1.0, max(0.0, _finite_float(raw_p, "probs")))
        sum_p += p
        if p >= thr:
            e_tp += p
            sum_yh += 1.0
    f1_den = sum_yh + sum_p
    return (2.0 * e_tp / f1_den) if f1_den > 0.0 else 0.0


def compute_oasis_f1_propensities(probs: Sequence[float], threshold_p: float = 0.5, *, exploration_floor: float = 0.15, max_population: int = 1_000_000) -> list[float]:
    thr = _finite_float(threshold_p, "threshold_p")
    flr = _finite_float(exploration_floor, "exploration_floor")
    cap = _non_bool_int(max_population, "max_population")
    if not (0.0 <= thr <= 1.0) or not (0.0 <= flr <= 1.0) or cap < 1:
        raise ValueError("threshold_p and exploration_floor must lie in [0, 1] and max_population >= 1")
    n = len(probs)
    if n > cap:
        raise ValueError(f"probs length ({n}) exceeds max_population ({cap})")
    if n == 0:
        return []
    f1_0 = _oasis_f1_baseline(probs, thr)
    w_pos, w_neg = 1.0 - 0.5 * f1_0, 0.5 * f1_0
    u_vals = [((w_pos if (p := min(1.0, max(0.0, float(rp)))) >= thr else w_neg) * math.sqrt(max(1e-4, p * (1.0 - p)))) for rp in probs]
    u_sum = sum(u_vals)
    if u_sum <= 0.0:
        return [1.0 / n] * n
    unif = flr / n
    scale = (1.0 - flr) / u_sum
    return [scale * u + unif for u in u_vals]


def _accumulate_pop_plugin(pop_probs: Sequence[float], thr: float) -> tuple[float, float, float, float]:
    tp = fp = fn = total_matches = 0.0
    for raw_p in pop_probs:
        p = min(1.0, max(0.0, _finite_float(raw_p, "pop_probs")))
        total_matches += p
        if p >= thr:
            tp += p
            fp += 1.0 - p
        else:
            fn += p
    return tp, fp, fn, total_matches


def _active_inference_corrections(pop_probs: Sequence[float], thr: float, sample_indices: Sequence[int], sample_labels: Sequence[int], sample_probs: Sequence[float]) -> tuple[float, float]:
    n_pop = len(pop_probs)
    n_samp = len(sample_indices)
    corr_tp = corr_fn = 0.0
    for idx_raw, y_raw, prob_raw in zip(sample_indices, sample_labels, sample_probs, strict=True):
        idx = _non_bool_int(idx_raw, "sample index")
        y_f = _finite_float(y_raw, "sample_labels")
        prob_f = _finite_float(prob_raw, "sample_probs")
        if not (0 <= idx < n_pop) or prob_f <= 0.0:
            raise ValueError("Invalid sample index or non-positive sampling probability")
        p_idx = min(1.0, max(0.0, float(pop_probs[idx])))
        delta = (y_f - p_idx) / (n_samp * prob_f)
        if p_idx >= thr:
            corr_tp += delta
        else:
            corr_fn += delta
    return corr_tp, corr_fn


def _classification_ratios(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    tp_c, fp_c, fn_c = max(0.0, tp), max(0.0, fp), max(0.0, fn)
    precision = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0.0 else 0.0
    recall = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0.0 else 0.0
    f1_den = 2.0 * tp_c + fp_c + fn_c
    f1 = (2.0 * tp_c / f1_den) if f1_den > 0.0 else 0.0
    return precision, recall, f1


def estimate_active_inference_metrics(pop_probs: Sequence[float], sample_indices: Sequence[int], sample_labels: Sequence[int], sample_probs: Sequence[float], *, threshold_p: float = 0.5, max_population: int = 1_000_000) -> dict[str, float]:
    thr = _finite_float(threshold_p, "threshold_p")
    cap = _non_bool_int(max_population, "max_population")
    if not (0.0 <= thr <= 1.0) or cap < 1:
        raise ValueError("threshold_p must lie in [0, 1] and max_population >= 1")
    if not (len(sample_indices) == len(sample_labels) == len(sample_probs)):
        raise ValueError("sample_indices, sample_labels, and sample_probs must have equal length")
    if len(pop_probs) > cap:
        raise ValueError(f"pop_probs length ({len(pop_probs)}) exceeds max_population ({cap})")
    if not pop_probs:
        if sample_indices:
            raise ValueError("Invalid sample index on empty population")
        return {"tp": 0.0, "fp": 0.0, "fn": 0.0, "total_matches": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp, fp, fn, total_matches = _accumulate_pop_plugin(pop_probs, thr)
    if sample_indices:
        corr_tp, corr_fn = _active_inference_corrections(pop_probs, thr, sample_indices, sample_labels, sample_probs)
        tp += corr_tp
        fp -= corr_tp
        fn += corr_fn
        total_matches += corr_tp + corr_fn
    precision, recall, f1 = _classification_ratios(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "total_matches": total_matches, "precision": precision, "recall": recall, "f1": f1}


def _solve_linear_system(mat: list[list[float]], rhs: list[float]) -> list[float]:
    m = len(rhs)
    aug = [[*row, rhs[i]] for i, row in enumerate(mat)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            continue
        aug[col], aug[piv] = aug[piv], aug[col]
        denom = aug[col][col]
        for r in range(col + 1, m):
            factor = aug[r][col] / denom
            for c in range(col, m + 1):
                aug[r][c] -= factor * aug[col][c]
    sol = [0.0] * m
    for r in range(m - 1, -1, -1):
        denom = aug[r][r]
        if abs(denom) < 1e-12:
            continue
        sol[r] = (aug[r][m] - sum(aug[r][c] * sol[c] for c in range(r + 1, m))) / denom
    return sol


def _logistic_grad_hess(xs: Sequence[Sequence[float]], ys: Sequence[int], theta: Sequence[float], reg: Sequence[float]) -> tuple[list[float], list[list[float]]]:
    m = len(theta)
    grad = [reg[j] * theta[j] for j in range(m)]
    hess = [[reg[i] if i == j else 0.0 for j in range(m)] for i in range(m)]
    for row, y in zip(xs, ys, strict=True):
        x_ext = [1.0, *row]
        p = _sigmoid(sum(t * x for t, x in zip(theta, x_ext, strict=True)))
        diff = p - float(y)
        wt = max(1e-9, p * (1.0 - p))
        for a in range(m):
            grad[a] += diff * x_ext[a]
            for b in range(a, m):
                hess[a][b] += wt * x_ext[a] * x_ext[b]
    for a in range(m):
        for b in range(a):
            hess[a][b] = hess[b][a]
    return grad, hess


def _fit_l2_logistic(xs: Sequence[Sequence[float]], ys: Sequence[int], l2: float) -> list[float]:
    d = len(xs[0]) if xs else 0
    theta = [0.0] * (d + 1)
    reg = [1e-6, *([l2] * d)]
    for _ in range(25):
        grad, hess = _logistic_grad_hess(xs, ys, theta, reg)
        step = _solve_linear_system(hess, grad)
        max_s = max((abs(s) for s in step), default=0.0)
        scale = min(1.0, 5.0 / max_s) if max_s > 5.0 else 1.0
        theta = [t - scale * s for t, s in zip(theta, step, strict=True)]
        if max_s < 1e-6:
            break
    return theta


def _stratified_fold_ids(labels: Sequence[int], k: int) -> list[int]:
    rng = random.Random(42)
    pos = [i for i, y in enumerate(labels) if y == 1]
    neg = [i for i, y in enumerate(labels) if y == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    fold_ids = [0] * len(labels)
    for rank, idx in enumerate(pos):
        fold_ids[idx] = rank % k
    for rank, idx in enumerate(neg):
        fold_ids[idx] = rank % k
    return fold_ids


def _clean_cl_inputs(features: Sequence[Sequence[float]], labels: Sequence[int]) -> tuple[list[list[float]], list[int]]:
    d = len(features[0])
    clean_x: list[list[float]] = []
    for row in features:
        if len(row) != d:
            raise ValueError("Invalid inconsistent feature dimensions")
        clean_x.append([_finite_float(x, "features") for x in row])
    bin_y = [1 if int(_finite_float(y, "labels")) else 0 for y in labels]
    return clean_x, bin_y


def detect_noisy_labels_confident_learning(features: Sequence[Sequence[float]], labels: Sequence[int], *, folds: int = 5, l2: float = 2.0) -> tuple[list[bool], list[float]]:
    folds_i = _non_bool_int(folds, "folds")
    l2_f = _finite_float(l2, "l2")
    if len(features) != len(labels) or folds_i < 2 or l2_f < 0.0:
        raise ValueError("Invalid features/labels length, folds < 2, or negative l2")
    n = len(labels)
    if n == 0:
        return [], []
    clean_x, bin_y = _clean_cl_inputs(features, labels)
    n_pos = sum(bin_y)
    if n_pos < 2 or (n - n_pos) < 2:
        return [True] * n, [1.0] * n
    k = min(folds_i, n)
    fold_ids = _stratified_fold_ids(bin_y, k)
    oof_p = [0.5] * n
    for f in range(k):
        tr_x = [clean_x[i] for i in range(n) if fold_ids[i] != f]
        tr_y = [bin_y[i] for i in range(n) if fold_ids[i] != f]
        theta = _fit_l2_logistic(tr_x, tr_y, l2_f)
        for i in range(n):
            if fold_ids[i] == f:
                oof_p[i] = _sigmoid(theta[0] + sum(t * x for t, x in zip(theta[1:], clean_x[i], strict=True)))
    pos_scores = [oof_p[i] for i in range(n) if bin_y[i] == 1]
    neg_scores = [1.0 - oof_p[i] for i in range(n) if bin_y[i] == 0]
    t_1, t_0 = sum(pos_scores) / len(pos_scores), sum(neg_scores) / len(neg_scores)
    self_conf = [oof_p[i] if bin_y[i] == 1 else 1.0 - oof_p[i] for i in range(n)]
    keep_mask = [not ((1.0 - p) >= t_0 and (p < t_1 or (1.0 - p) > p)) if y == 1 else not (p >= t_1 and ((1.0 - p) < t_0 or p > (1.0 - p))) for p, y in zip(oof_p, bin_y, strict=True)]
    return keep_mask, self_conf


def apply_beta_calibration(raw_probs: Sequence[float], a: float, b: float, c: float) -> list[float]:
    a_f = _finite_float(a, "a")
    b_f = _finite_float(b, "b")
    c_f = _finite_float(c, "c")
    return [_sigmoid(a_f * math.log(cp := _clip_prob(p)) - b_f * math.log(1.0 - cp) + c_f) for p in raw_probs]


def _beta_nll(params: Sequence[float], lp: Sequence[float], l1p: Sequence[float], ys: Sequence[float], max_eta: float) -> float:
    a, b, c, eta = params
    pen = (1e4 * a * a if a < 0.0 else 0.0) + (1e4 * b * b if b < 0.0 else 0.0)
    if eta < 0.0:
        pen += 1e4 * eta * eta
    elif eta > max_eta:
        pen += 1e4 * (eta - max_eta) ** 2
    a_c, b_c, eta_c = max(0.0, a), max(0.0, b), min(max_eta, max(0.0, eta))
    nll = 0.0
    for lpi, l1pi, y in zip(lp, l1p, ys, strict=True):
        q = _sigmoid(a_c * lpi - b_c * l1pi + c)
        q_obs = _clip_prob((1.0 - eta_c) * q + eta_c * (1.0 - q), 1e-12)
        nll -= y * math.log(q_obs) + (1.0 - y) * math.log(1.0 - q_obs)
    reg = 1e-3 * ((a_c - 1.0) ** 2 + (b_c - 1.0) ** 2 + c * c + eta_c * eta_c)
    return nll / len(ys) + reg + pen


def _nm_simplex_step(simplex: list[tuple[float, list[float]]], lp: Sequence[float], l1p: Sequence[float], ys: Sequence[float], max_eta: float) -> list[tuple[float, list[float]]]:
    dim = len(simplex) - 1
    centroid = [sum(simplex[i][1][j] for i in range(dim)) / dim for j in range(dim)]
    worst_val, worst_pt = simplex[-1]
    refl = [centroid[j] + (centroid[j] - worst_pt[j]) for j in range(dim)]
    f_refl = _beta_nll(refl, lp, l1p, ys, max_eta)
    if simplex[0][0] <= f_refl < simplex[-2][0]:
        simplex[-1] = (f_refl, refl)
        return simplex
    if f_refl < simplex[0][0]:
        exp_pt = [centroid[j] + 2.0 * (refl[j] - centroid[j]) for j in range(dim)]
        f_exp = _beta_nll(exp_pt, lp, l1p, ys, max_eta)
        simplex[-1] = (f_exp, exp_pt) if f_exp < f_refl else (f_refl, refl)
        return simplex
    contr = [centroid[j] + 0.5 * (worst_pt[j] - centroid[j]) for j in range(dim)]
    f_contr = _beta_nll(contr, lp, l1p, ys, max_eta)
    if f_contr < worst_val:
        simplex[-1] = (f_contr, contr)
        return simplex
    best_pt = simplex[0][1]
    return [simplex[0]] + [(_beta_nll(pt := [best_pt[j] + 0.5 * (simplex[i][1][j] - best_pt[j]) for j in range(dim)], lp, l1p, ys, max_eta), pt) for i in range(1, dim + 1)]


def _run_beta_nelder_mead(start: Sequence[float], lp: Sequence[float], l1p: Sequence[float], ys: Sequence[float], max_eta: float) -> tuple[float, list[float]]:
    steps = (0.5, 0.5, 0.5, max(0.05, 0.3 * max_eta))
    pts = [list(start)] + [[start[j] + (steps[j] if j == i else 0.0) for j in range(4)] for i in range(4)]
    simplex = [(_beta_nll(pt, lp, l1p, ys, max_eta), pt) for pt in pts]
    for _ in range(250):
        simplex.sort(key=lambda item: item[0])
        if simplex[-1][0] - simplex[0][0] < 1e-9:
            break
        simplex = _nm_simplex_step(simplex, lp, l1p, ys, max_eta)
    simplex.sort(key=lambda item: item[0])
    return simplex[0]


def fit_noise_aware_beta_calibration(raw_probs: Sequence[float], labels: Sequence[int], *, max_eta: float = 0.30) -> tuple[float, float, float, float]:
    eta_f = _finite_float(max_eta, "max_eta")
    if len(raw_probs) != len(labels) or not (0.0 <= eta_f < 0.5):
        raise ValueError("raw_probs and labels must match in length and max_eta must lie in [0, 0.5)")
    if not raw_probs:
        return 1.0, 1.0, 0.0, 0.0
    clipped = [_clip_prob(p) for p in raw_probs]
    lp = [math.log(p) for p in clipped]
    l1p = [math.log(1.0 - p) for p in clipped]
    ys = [1.0 if int(_finite_float(y, "labels")) else 0.0 for y in labels]
    cand_a = _run_beta_nelder_mead((1.0, 1.0, 0.0, 0.0), lp, l1p, ys, eta_f)
    cand_b = _run_beta_nelder_mead((1.0, 1.0, 0.0, min(0.10, eta_f)), lp, l1p, ys, eta_f)
    _, best = cand_a if cand_a[0] <= cand_b[0] else cand_b
    return max(0.0, best[0]), max(0.0, best[1]), best[2], min(eta_f, max(0.0, best[3]))


def _binom_cdf_le(k: int, n: int, alpha: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    if k < 0:
        return 0.0
    la, l1a = math.log(alpha), math.log(1.0 - alpha)
    ln_fact_n = math.lgamma(n + 1)
    log_terms = [ln_fact_n - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * la + (n - j) * l1a for j in range(k + 1)]
    m_log = max(log_terms)
    return min(1.0, math.exp(m_log) * sum(math.exp(t - m_log) for t in log_terms))


def _resolve_ltt_grid(upper_grid: Sequence[float] | None) -> tuple[float, ...]:
    if upper_grid is None:
        return tuple(step / 100.0 for step in range(99, 50, -1))
    if not upper_grid:
        raise ValueError("upper_grid must be non-empty")
    vals = sorted({_finite_float(g, "upper_grid") for g in upper_grid}, reverse=True)
    if any(not (0.5 < g < 1.0) for g in vals):
        raise ValueError("upper_grid thresholds must lie strictly in (0.5, 1.0)")
    return tuple(vals)


def _validate_uniform_weights(sample_weights: Sequence[float] | None, n_probs: int) -> None:
    if sample_weights is None:
        return
    if len(sample_weights) != n_probs:
        raise ValueError("sample_weights and cal_probs must have equal length")
    if not sample_weights:
        return
    ws = [_finite_float(w, "sample_weights") for w in sample_weights]
    if any(w <= 0.0 for w in ws):
        raise ValueError("sample_weights must be strictly positive")
    w0 = ws[0]
    if any(abs(w - w0) > 1e-9 * max(1.0, abs(w0)) for w in ws):
        # shortcut: exact Binomial LTT requires uniform i.i.d. calibration draws, upgrade to weighted Hoeffding/Bentkus e-values for stratified weights
        raise ValueError("certify_ltt_3zone_thresholds requires uniform i.i.d. sample_weights")


def _fst_certify_upper(pairs: Sequence[tuple[float, int]], grid: Sequence[float], *, alpha: float, delta_half: float) -> float | None:
    m_min = math.ceil(math.log(delta_half) / math.log(1.0 - alpha))
    certified: float | None = None
    for tau in grid:
        m = k_err = 0
        for p, y in pairs:
            if p >= tau:
                m += 1
                k_err += 1 - y
        if m < m_min and certified is None:
            continue
        if _binom_cdf_le(k_err, m, alpha) > delta_half:
            break
        certified = tau
    return certified


def _validate_ltt_args(n_probs: int, n_labels: int, alpha_fdr: float, alpha_fnr: float, delta: float) -> tuple[float, float, float]:
    a_fdr = _finite_float(alpha_fdr, "alpha_fdr")
    a_fnr = _finite_float(alpha_fnr, "alpha_fnr")
    d_val = _finite_float(delta, "delta")
    if n_probs != n_labels:
        raise ValueError("cal_probs and labels must have equal length")
    if not (0.0 < a_fdr < 1.0) or not (0.0 < a_fnr < 1.0) or not (0.0 < d_val < 1.0):
        raise ValueError("alpha_fdr, alpha_fnr, and delta must lie in (0, 1)")
    return a_fdr, a_fnr, d_val


def certify_ltt_3zone_thresholds(
    cal_probs: Sequence[float], labels: Sequence[int], *, alpha_fdr: float = 0.05, alpha_fnr: float = 0.05, delta: float = 0.05, upper_grid: Sequence[float] | None = None, sample_weights: Sequence[float] | None = None
) -> tuple[float, float] | None:
    """Certify i.i.d. 3-zone (tau_lo, tau_hi) thresholds; alpha_fnr bounds auto-non-match False Omission Rate (FOR = FN / (TN + FN)) on p <= tau_lo."""
    a_fdr, a_fnr, d_val = _validate_ltt_args(len(cal_probs), len(labels), alpha_fdr, alpha_fnr, delta)
    grid = _resolve_ltt_grid(upper_grid)
    _validate_uniform_weights(sample_weights, len(cal_probs))
    pairs = [(min(1.0, max(0.0, _finite_float(p, "cal_probs"))), 1 if int(_finite_float(y, "labels")) else 0) for p, y in zip(cal_probs, labels, strict=True)]
    if not pairs or ((a_fdr < 0.05 or a_fnr < 0.05) and len(pairs) < 1000):
        return None
    tau_hi = _fst_certify_upper(pairs, grid, alpha=a_fdr, delta_half=d_val / 2.0)
    if tau_hi is None:
        return None
    dual_pairs = [(1.0 - p, 1 - y) for p, y in pairs]
    tau_lo_dual = _fst_certify_upper(dual_pairs, grid, alpha=a_fnr, delta_half=d_val / 2.0)
    if tau_lo_dual is None:
        return None
    return round(1.0 - tau_lo_dual, 2 if upper_grid is None else 12), tau_hi
