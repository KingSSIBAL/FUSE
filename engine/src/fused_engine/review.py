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
    from collections.abc import Iterator, Mapping, Sequence


def _source_meta(con: Any, src: Any, *, preferred_uid: str | None = None) -> tuple[str, dict[str, str], str, str, str, str, str, str]:
    if isinstance(src, (list, tuple)):
        ps = [Path(p).resolve() for p in src if Path(p).is_file() and su.is_valid_parquet(Path(p))]
        if not ps:
            raise ValueError("No valid Parquet files found in sequence")
        src_sql = f"read_parquet([{', '.join(su.sql_str(p) for p in ps)}], union_by_name=true)"
    else:
        s, p = str(src), Path(str(src))
        if s.endswith(".parquet") or p.is_file():
            src_sql = f"read_parquet({su.sql_str(p.resolve())})"
        elif p.is_dir():
            fs = sorted(f.resolve() for f in p.glob("**/*.parquet") if su.is_valid_parquet(f))
            if not fs:
                raise ValueError(f"No Parquet files found in directory '{p}'")
            src_sql = f"read_parquet([{', '.join(su.sql_str(f) for f in fs)}], union_by_name=true)"
        else:
            src_sql = su.escape_identifier(s)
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
    plain_sub, comp_sub, raw_comp_sub = f"SELECT tok FROM {q_tbl} WHERE NOT is_comp", f"SELECT tok FROM {q_tbl} WHERE is_comp", f"SELECT raw_tok FROM {q_tbl} WHERE is_comp"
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
    return f" AND NOT EXISTS (SELECT 1 FROM {q_tbl} p WHERE {m1} OR {m2})"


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
            " UNION ALL SELECT unique_id, source_dataset, best_candidate_id, best_candidate_src, "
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
    """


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
        """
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
        "SELECT hash(canon_src_l, uid_l, canon_src_r, uid_r)::UBIGINT AS pair_id, "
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
        "SELECT canon_src_l, uid_l, canon_src_r, uid_r, match_weight, match_probability "
        f"FROM ({rel_sql}) "
        f"ORDER BY hash(hash({s_tok}, canon_src_l, uid_l, canon_src_r, uid_r)) ASC, canon_src_l ASC, uid_l ASC, canon_src_r ASC, uid_r ASC "
        f"LIMIT {int(limit_k)}"
    )
    return _format_band_sample_rows(con.execute(q).fetchall(), band, seed, default_mw=default_mw)


def _sample_band0_count_and_rows(con: Any, b0_sql: str, limit_k: int, seed: int, *, default_mw: float) -> tuple[int, list[dict[str, Any]]]:
    cnt = int((con.execute(f"SELECT COUNT(*) FROM ({b0_sql})").fetchone() or (0,))[0])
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
            "SELECT b.pair_id, ANY_VALUE(b.canon_src_l) AS canon_src_l, ANY_VALUE(b.uid_l) AS uid_l, "
            "ANY_VALUE(b.canon_src_r) AS canon_src_r, ANY_VALUE(b.uid_r) AS uid_r, "
            "MAX(b.match_weight) AS match_weight, MAX(b.match_probability) AS match_probability "
            f"FROM ({blocked_norm}) b ANTI JOIN {q_ho_scored} s ON b.pair_id = s.pair_id "
            "GROUP BY b.pair_id"
        )
    return (
        "SELECT pair_id, ANY_VALUE(canon_src_l) AS canon_src_l, ANY_VALUE(uid_l) AS uid_l, "
        "ANY_VALUE(canon_src_r) AS canon_src_r, ANY_VALUE(uid_r) AS uid_r, "
        "MAX(match_weight) AS match_weight, MAX(match_probability) AS match_probability "
        f"FROM ({scored_norm_sql}) WHERE match_weight < {c0} GROUP BY pair_id"
    )


def _infer_holdout_multi_source(con: Any, q_ho: str, has_src_cols: bool, def_src: str, multi_source: bool | None) -> bool:
    if multi_source is not None:
        return bool(multi_source)
    if not has_src_cols:
        return False
    rows = con.execute(f"SELECT DISTINCT canon_src_l FROM {q_ho} UNION SELECT DISTINCT canon_src_r FROM {q_ho}").fetchall()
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
                f"CREATE OR REPLACE TEMP TABLE {q_ho} AS "
                "SELECT pair_id, ANY_VALUE(canon_src_l) AS canon_src_l, ANY_VALUE(uid_l) AS uid_l, "
                "ANY_VALUE(canon_src_r) AS canon_src_r, ANY_VALUE(uid_r) AS uid_r, "
                "MAX(match_weight) AS match_weight, MAX(match_probability) AS match_probability, "
                f"CASE WHEN MAX(match_weight) >= {c2} THEN 3 WHEN MAX(match_weight) >= {c1} THEN 2 ELSE 1 END AS band "
                f"FROM ({scored_norm}) WHERE match_weight >= {c0} GROUP BY pair_id"
            )
            is_multi = _infer_holdout_multi_source(con, q_ho, has_src_cols, def_src, multi_source)
            for b_val, cnt_val in con.execute(f"SELECT band, COUNT(*) FROM {q_ho} GROUP BY band").fetchall():
                n_h[int(b_val)] = int(cnt_val)
            for b in (1, 2, 3):
                if n_h[b] > 0:
                    b_sql = f"SELECT canon_src_l, uid_l, canon_src_r, uid_r, match_weight, match_probability FROM {q_ho} WHERE band = {b}"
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
