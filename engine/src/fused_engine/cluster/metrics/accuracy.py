"""Pairwise truth-space metrics and O(N) spillable Extended B-Cubed accuracy evaluation."""

from __future__ import annotations

import sys
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _configured_source_canon_map, _qualify_uid_sql
from fused_engine.splink_layer.training import (
    compute_splink_pairwise_truth_space,
    extract_truth_space_metrics_at_threshold,
)

from .truth_resolution import (
    _clusters_fully_source_prefixed,
    _has_native_src_colon_pks,
    _is_explicit_single_dedupe,
    _preferred_pair_uid,
    _strip_pfx_uid_sql,
    clean_truth_expr,
    verify_truth_cluster_cardinality,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import duckdb


def _pairwise_norm_scored_sql(
    scored_table: str,
    s_cols: Sequence[str],
    sl: str,
    sr: str,
    src_l: str,
    src_r: str,
    t_srcs_sql: str,
    src_canon_map: Mapping[str, str] | None,
    *,
    strip_same_src_pfx: bool = True,
) -> str:
    q_sl, q_sr = su.escape_identifier(src_l), su.escape_identifier(src_r)
    q_ul, q_ur = su.escape_identifier(sl), su.escape_identifier(sr)
    c_sl = su.canon_src_sql(q_sl, src_canon_map, default_empty=None)
    c_sr = su.canon_src_sql(q_sr, src_canon_map, default_empty=None)
    repl = {
        src_l.lower(): f"{c_sl} AS {q_sl}",
        src_r.lower(): f"{c_sr} AS {q_sr}",
        sl.lower(): f"{_qualify_uid_sql(q_ul, q_sl, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_same_src_pfx)} AS {q_ul}",
        sr.lower(): f"{_qualify_uid_sql(q_ur, q_sr, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_same_src_pfx)} AS {q_ur}",
    }
    cols_sql = ", ".join(repl.get(c.lower(), su.escape_identifier(c)) for c in s_cols)
    return f"SELECT {cols_sql} FROM {su.escape_identifier(scored_table)} WHERE {c_sl} IN ({t_srcs_sql}) AND {c_sr} IN ({t_srcs_sql})"  # noqa: S608


def _call_splink_pairwise_truth_space(
    con: duckdb.DuckDBPyConnection,
    scored_table: str,
    truth_table: str,
    uid_col: str,
    clean_truth_sql: str,
    link_type: str | None,
    single_dedupe: bool,
) -> list[dict[str, Any]]:
    runner_mod = sys.modules.get("fused_engine.cluster.runner")
    override = getattr(runner_mod, "compute_splink_pairwise_truth_space", None) if runner_mod is not None else None
    if override is not None and override is not compute_splink_pairwise_truth_space:
        res: list[dict[str, Any]] = override(
            con=con,
            scored_table=scored_table,
            truth_table=truth_table,
            uid_col=uid_col,
            clean_truth_sql=clean_truth_sql,
            link_type=link_type,
            single_dedupe=single_dedupe,
        )
        return res
    return compute_splink_pairwise_truth_space(
        con=con,
        scored_table=scored_table,
        truth_table=truth_table,
        uid_col=uid_col,
        clean_truth_sql=clean_truth_sql,
        link_type=link_type,
        single_dedupe=single_dedupe,
    )


def compute_pairwise_truth_space(
    con: duckdb.DuckDBPyConnection,
    scored_table: str,
    truth_table: str,
    truth_col: str = "cluster",
    link_type: str | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    eff_lt = link_type
    if eff_lt is None and isinstance(cfg, Mapping) and cfg.get("link_mode"):
        eff_lt = su.resolve_link_type(
            dict(cfg), max(1, len(su.resolve_input_tables(con, cfg)) or len(cfg.get("sources") or ()) or 2)
        )
    verify_truth_cluster_cardinality(con, truth_table, truth_col, link_type=eff_lt)
    t_cols = {
        str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {su.escape_identifier(truth_table)}").fetchall()
    }
    s_cols = [str(r[0]) for r in con.execute(f"DESCRIBE {su.escape_identifier(scored_table)}").fetchall()]
    pref_uid = _preferred_pair_uid(cfg)
    sl = su.resolve_pair_id_col(s_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l"
    sr = su.resolve_pair_id_col(s_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r"
    s_base = (
        sl[:-2]
        if sl.lower().endswith("_l") and sr.lower().endswith("_r") and sl[:-2].lower() == sr[:-2].lower()
        else None
    )
    t_uid: str = (t_cols.get(s_base.lower()) if s_base else None) or su.resolve_unique_id_col(con, truth_table, cfg=cfg)
    r_col = t_cols.get(truth_col.lower(), t_cols.get("cluster", truth_col))
    clean_sql, s_lmap = clean_truth_expr(su.escape_identifier(r_col)), {c.lower(): c for c in s_cols}
    tmp_tv: str | None = None
    tmp_sv: str | None = None
    target_scored, target_truth, target_uid = scored_table, truth_table, t_uid
    src_canon_map = _configured_source_canon_map(cfg)
    single_dedupe = _is_explicit_single_dedupe(cfg)
    use_src_norm = (
        "source_dataset" in t_cols and {"source_dataset_l", "source_dataset_r"} <= set(s_lmap) and not single_dedupe
    )
    need_remap = bool(
        s_base
        and s_base.lower() not in t_cols
        and f"{t_uid.lower()}_l" not in s_lmap
        and s_base.lower() != r_col.lower()
    )
    strip_pfx = True
    if use_src_norm:
        strip_pfx = not _has_native_src_colon_pks(
            con,
            su.escape_identifier(truth_table),
            su.escape_identifier(t_uid),
            su.escape_identifier(t_cols["source_dataset"]),
            src_canon_map,
        )
    try:
        if use_src_norm:
            tmp_sv = f"_fused_truth_sc_{uuid.uuid4().hex[:8]}"
            q_tsrc = su.escape_identifier(t_cols["source_dataset"])
            t_srcs_sql = f"SELECT DISTINCT {su.canon_src_sql(q_tsrc, src_canon_map, default_empty=None)} FROM {su.escape_identifier(truth_table)} WHERE {q_tsrc} IS NOT NULL"  # noqa: S608
            sc_sql = _pairwise_norm_scored_sql(
                scored_table,
                s_cols,
                sl,
                sr,
                s_lmap["source_dataset_l"],
                s_lmap["source_dataset_r"],
                t_srcs_sql,
                src_canon_map,
                strip_same_src_pfx=strip_pfx,
            )
            con.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(tmp_sv)} AS {sc_sql}")
            target_scored = tmp_sv
        if need_remap or use_src_norm:
            tmp_tv = f"_fused_truth_uid_{uuid.uuid4().hex[:8]}"
            target_uid = str(s_base) if need_remap else t_uid
            q_tu = su.escape_identifier(t_uid)
            if use_src_norm:
                q_tsrc = su.escape_identifier(t_cols["source_dataset"])
                src_sel = f"{su.canon_src_sql(q_tsrc, src_canon_map, default_empty=None)} AS {q_tsrc}, "
                u_sel = f"{_qualify_uid_sql(q_tu, q_tsrc, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_pfx)} AS {su.escape_identifier(target_uid)}"
            else:
                src_sel = f"{su.escape_identifier(t_cols['source_dataset'])}, " if "source_dataset" in t_cols else ""
                u_sel = f"{q_tu} AS {su.escape_identifier(target_uid)}"
            r_sel = f", {su.escape_identifier(r_col)}" if r_col.lower() != target_uid.lower() else ""
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(tmp_tv)} AS SELECT {src_sel}{u_sel}{r_sel} FROM {su.escape_identifier(truth_table)}"  # noqa: S608
            )
            target_truth = tmp_tv
        return _call_splink_pairwise_truth_space(
            con=con,
            scored_table=target_scored,
            truth_table=target_truth,
            uid_col=target_uid,
            clean_truth_sql=clean_sql,
            link_type=eff_lt,
            single_dedupe=single_dedupe,
        )
    finally:
        su.drop_rel(con, tmp_sv)
        su.drop_rel(con, tmp_tv)


def compute_pairwise_truth_metrics(
    con: duckdb.DuckDBPyConnection,
    scored_table: str,
    truth_table: str,
    truth_col: str = "cluster",
    threshold_weight: float | None = 0.0,
    link_type: str | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    recs = compute_pairwise_truth_space(
        con=con, scored_table=scored_table, truth_table=truth_table, truth_col=truth_col, link_type=link_type, cfg=cfg
    )
    return extract_truth_space_metrics_at_threshold(recs, threshold_weight=threshold_weight)


def _bcubed_src_key_sql(
    col_expr: str, src_expr: str, src_canon_map: Mapping[str, str] | None, *, strip_same_src_pfx: bool = False
) -> str:
    u_str = f"CAST({col_expr} AS VARCHAR)"
    c_src = su.canon_src_sql(src_expr, src_canon_map, lower=True, default_empty=None)
    if strip_same_src_pfx:
        pfx = f"split_part({u_str}, ':', 1)"
        rest = f"substr({u_str}, strpos({u_str}, ':') + 1)"
        c_pfx = su.canon_src_sql(pfx, src_canon_map, lower=True, default_empty=None)
        u_norm = f"CASE WHEN strpos({u_str}, ':') > 0 AND TRIM({pfx}) != '' AND {c_pfx} = {c_src} THEN {rest} ELSE {u_str} END"
    else:
        u_norm = u_str
    s_blank = f"({src_expr} IS NULL OR TRIM(CAST({src_expr} AS VARCHAR)) = '')"
    s_part = f"CASE WHEN {s_blank} THEN 'N:' ELSE 'S' || CAST(length({c_src}) AS VARCHAR) || ':' || {c_src} || ':' END"
    return f"CASE WHEN {col_expr} IS NULL THEN NULL ELSE ({s_part} || {u_norm}) END"


def _bcubed_join_and_uid_sql(
    con: duckdb.DuckDBPyConnection,
    c_id: str,
    t_id: str,
    c_cols: Mapping[str, str],
    t_cols: Mapping[str, str],
    q_cu: str,
    q_tu: str,
    src_canon_map: Mapping[str, str],
    cfg: Mapping[str, Any] | None,
) -> tuple[str, str, str]:
    if "source_dataset" in c_cols and "source_dataset" in t_cols:
        q_cs = su.escape_identifier(c_cols["source_dataset"])
        q_ts = su.escape_identifier(t_cols["source_dataset"])
        strip_both = not (
            _has_native_src_colon_pks(con, t_id, q_tu, q_ts, src_canon_map)
            or _has_native_src_colon_pks(con, c_id, q_cu, q_cs, src_canon_map)
        )
        c_key = _bcubed_src_key_sql(f"c.{q_cu}", f"c.{q_cs}", src_canon_map, strip_same_src_pfx=strip_both)
        t_key = _bcubed_src_key_sql(f"t.{q_tu}", f"t.{q_ts}", src_canon_map, strip_same_src_pfx=strip_both)
        return f"{c_key} = {t_key}", t_key, c_key
    if "source_dataset" in t_cols:
        q_ts = su.escape_identifier(t_cols["source_dataset"])
        t_src_ref = f"t.{q_ts}"
        if not _is_explicit_single_dedupe(cfg):
            t_srcs = f"SELECT DISTINCT {su.canon_src_sql(q_ts, src_canon_map, default_empty=None)} AS s FROM {t_id} WHERE {q_ts} IS NOT NULL"  # noqa: S608
            if _clusters_fully_source_prefixed(con, c_id, q_cu, t_srcs, cfg=cfg):
                strip_t = not _has_native_src_colon_pks(
                    con, t_id, q_tu, q_ts, src_canon_map, peer_ident=c_id, q_peer_uid=q_cu
                )
                ncu = _strip_pfx_uid_sql(f"c.{q_cu}", src_canon_map, lower_pfx=True)
                ntu = _qualify_uid_sql(
                    f"t.{q_tu}", t_src_ref, src_canon_map, lower_pfx=True, strip_same_src_pfx=strip_t
                )
                return f"{ncu} = {ntu}", ntu, ncu
        uid_expr = _bcubed_src_key_sql(f"t.{q_tu}", t_src_ref, src_canon_map, strip_same_src_pfx=False)
        return f"CAST(c.{q_cu} AS VARCHAR) = CAST(t.{q_tu} AS VARCHAR)", uid_expr, f"CAST(c.{q_cu} AS VARCHAR)"
    return (
        f"CAST(c.{q_cu} AS VARCHAR) = CAST(t.{q_tu} AS VARCHAR)",
        f"CAST(t.{q_tu} AS VARCHAR)",
        f"CAST(c.{q_cu} AS VARCHAR)",
    )


def compute_bcubed_metrics(
    con: duckdb.DuckDBPyConnection,
    clustered_table: str,
    truth_table: str,
    truth_col: str = "cluster",
    cfg: Mapping[str, Any] | None = None,
    *,
    link_type: str | None = None,
) -> dict[str, float]:
    c_id = su.escape_identifier(clustered_table)
    t_id = su.escape_identifier(truth_table)
    c_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {c_id}").fetchall()}
    t_cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {t_id}").fetchall()}
    q_cu = su.escape_identifier(c_cols.get("unique_id", c_cols.get("id", "unique_id")))
    q_tu = su.escape_identifier(su.resolve_unique_id_col(con, truth_table, cfg=cfg))
    clean_sql = clean_truth_expr(
        f"t.{su.escape_identifier(t_cols.get(truth_col.lower(), t_cols.get('cluster', truth_col)))}"
    )
    src_canon_map = _configured_source_canon_map(cfg)
    join_cond, uid_expr, c_uid_expr = _bcubed_join_and_uid_sql(
        con, c_id, t_id, c_cols, t_cols, q_cu, q_tu, src_canon_map, cfg
    )
    eff_lt = su.normalize_link_mode(
        link_type or (cfg.get("link_mode") if isinstance(cfg, Mapping) else None), default=""
    )
    scope_dedupe = (
        "source_dataset" in t_cols and not _is_explicit_single_dedupe(cfg) and eff_lt in ("dedupe", "dedupe_only")
    )
    src_scope_expr = (
        f"COALESCE({su.canon_src_sql(f't.{su.escape_identifier(t_cols["source_dataset"])}', src_canon_map, default_empty=None)}, '')"
        if scope_dedupe
        else "''"
    )
    pred_is_sing = f"(c.{q_cu} IS NULL OR c.cluster_id IS NULL)"
    pred_cid_sql = f"struct_pack(is_singleton := {pred_is_sing}, cluster_id := COALESCE(CAST(c.cluster_id AS VARCHAR), ''), uid := CASE WHEN {pred_is_sing} THEN COALESCE({uid_expr}, '') ELSE '' END)"
    truth_cid_sql = (
        f"struct_pack(is_singleton := ({clean_sql}) IS NULL, "
        f"src := CASE WHEN ({clean_sql}) IS NULL THEN '' ELSE {src_scope_expr} END, "
        f"cid := COALESCE(({clean_sql}), ''), "
        f"uid := CASE WHEN ({clean_sql}) IS NULL THEN COALESCE({uid_expr}, '') ELSE '' END)"
    )
    q = (
        f"WITH joined AS (SELECT {uid_expr} AS uid, {pred_cid_sql} AS pred_cid, {truth_cid_sql} AS truth_cid FROM {t_id} t LEFT JOIN {c_id} c ON {join_cond}), "  # noqa: S608
        "invalid_joined AS (SELECT COUNT(*)::BIGINT AS n FROM (SELECT uid FROM joined GROUP BY uid HAVING uid IS NULL OR COUNT(*) > 1)), "
        f"invalid_clusters AS (SELECT COUNT(*)::BIGINT AS n FROM (SELECT {c_uid_expr} AS cuid FROM {c_id} c GROUP BY 1 HAVING cuid IS NULL OR COUNT(*) > 1)), "
        "pc AS (SELECT pred_cid, COUNT(*)::DOUBLE AS ps FROM joined GROUP BY pred_cid), tc AS (SELECT truth_cid, COUNT(*)::DOUBLE AS ts FROM joined GROUP BY truth_cid), "
        "ic AS (SELECT pred_cid, truth_cid, COUNT(*)::DOUBLE AS isz FROM joined GROUP BY pred_cid, truth_cid) "
        "SELECT COALESCE(SUM((ic.isz * ic.isz) / pc.ps) / NULLIF(SUM(ic.isz), 0), 0.0), "
        "COALESCE(SUM((ic.isz * ic.isz) / tc.ts) / NULLIF(SUM(ic.isz), 0), 0.0), "
        "(SELECT n FROM invalid_joined) + (SELECT n FROM invalid_clusters) "
        "FROM ic JOIN pc ON ic.pred_cid = pc.pred_cid JOIN tc ON ic.truth_cid = tc.truth_cid"
    )
    row = con.execute(q).fetchone()
    if row and int(row[2] or 0) > 0:
        raise ValueError(
            f"BCUBED_INVALID_UIDS: B-Cubed metrics require non-null, unique effective UIDs; found {int(row[2])} invalid UID group(s) across clustered and truth tables."
        )
    b3_p, b3_r = (float(row[0] or 0.0), float(row[1] or 0.0)) if row else (0.0, 0.0)
    return {
        "b3_precision": round(b3_p, 6),
        "b3_recall": round(b3_r, 6),
        "b3_f1": round((2.0 * b3_p * b3_r / (b3_p + b3_r)) if (b3_p + b3_r) > 0.0 else 0.0, 6),
    }
