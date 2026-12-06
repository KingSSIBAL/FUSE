"""Clustering runner, graph metrics (P-06, A-06), Extended B-Cubed & truth evaluation (P-12, S-02, A-05)."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sqlalchemy import select, text

from fused_engine import sqlutil as su
from fused_engine.splink_layer import cluster as sc
from fused_engine.splink_layer.training import (
    compute_splink_pairwise_truth_space as compute_splink_pairwise_truth_space,
)
from fused_engine.storage.models import (
    LabelSet,
    ReviewRound,
    canonical_model_version_id,
    resolve_model_version,
    version_variants,
)

from .correlation import cluster_correlation_leiden
from .incremental import _configured_source_canon_map, _qualify_uid_sql, _strip_src_pfx
from .incremental import match_incremental_subgraph as match_incremental_subgraph
from .incremental import persist_incremental_results as persist_incremental_results
from .incremental import rollback_incremental_staging as rollback_incremental_staging
from .metrics import HAIRBALL_EDGE_LIMIT as HAIRBALL_EDGE_LIMIT
from .metrics import HAIRBALL_NODE_LIMIT as HAIRBALL_NODE_LIMIT
from .metrics import PLACEHOLDER_TRUTH_VALUES as PLACEHOLDER_TRUTH_VALUES
from .metrics import TRUTH_PAIR_CAP as TRUTH_PAIR_CAP
from .metrics import GraphMetricsSummary as GraphMetricsSummary
from .metrics import _clusters_fully_source_prefixed as _clusters_fully_source_prefixed
from .metrics import _extra_known_sources as _extra_known_sources
from .metrics import _filter_valid_parquet_iter, _preferred_pair_uid, _resolve_edge_source, _valid_parquet_paths
from .metrics import _is_explicit_single_dedupe as _is_explicit_single_dedupe
from .metrics import _resolve_cfg_input_tables as _resolve_cfg_input_tables
from .metrics import clean_truth_expr as clean_truth_expr
from .metrics import compute_bcubed_metrics as compute_bcubed_metrics
from .metrics import compute_cluster_graph_metrics as compute_cluster_graph_metrics
from .metrics import compute_pairwise_truth_metrics as compute_pairwise_truth_metrics
from .metrics import compute_pairwise_truth_space as compute_pairwise_truth_space
from .metrics import resolve_all_truth_tables as resolve_all_truth_tables
from .metrics import resolve_truth_table_and_col as resolve_truth_table_and_col
from .metrics import summarize_cluster_sizes as summarize_cluster_sizes
from .metrics import verify_truth_cluster_cardinality as verify_truth_cluster_cardinality
from .persist import _resolve_clusters_uid_col as _resolve_clusters_uid_col
from .persist import _stage_parquet_path
from .persist import apply_bridge_resolution_to_clusters as apply_bridge_resolution_to_clusters
from .persist import persist_clusters as persist_clusters
from .persist import resolve_clusters_uid_col as resolve_clusters_uid_col

if TYPE_CHECKING:
    import duckdb

    from fused_engine.schemas import JobContext

logger = logging.getLogger(__name__)


@dataclass
class ClusterSummary:
    output_table: str
    total_clusters: int = 0
    singletons: int = 0
    multi_record_clusters: int = 0
    max_cluster_size: int = 0
    total_records: int = 0
    method: str = "connected_components"


def _discover_entity_input_tables(
    con: duckdb.DuckDBPyConnection,
    input_tables: Sequence[str] | str | None,
    ctx: JobContext | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> list[str]:
    eff_cfg: Any = (
        cfg
        if cfg is not None
        else (
            ctx.store.read_config()
            if (ctx is not None and hasattr(ctx.store, "read_config"))
            else {"link_mode": "link_and_dedupe"}
        )
    )
    raw = (
        ([input_tables] if isinstance(input_tables, str) else list(input_tables))
        if input_tables is not None
        else list(_resolve_cfg_input_tables(con, eff_cfg).values())
    )
    out: list[str] = []
    for t_name in raw:
        with contextlib.suppress(Exception):
            cols = {c.lower() for c in su.describe_cols(con, t_name)}
            if not ({"unique_id_l", "unique_id_r"} <= cols or {"src", "dst"} <= cols):
                out.append(t_name)
    return out


def _resolve_edges_cache_key(p_paths: list[Path], ctx: JobContext | None) -> tuple[Path | None, str, str]:
    cache_dir = (
        ctx.store.project_dir / "cache" if (ctx is not None and not getattr(ctx.store, "in_memory", True)) else None
    )
    raw_v = str((ctx.params or {}).get("model_version") or "") if ctx is not None else ""
    v_tag = (raw_v if raw_v.startswith("v") else f"v{raw_v}") if raw_v else "v0001"
    parts = p_paths[0].parts
    for idx in range(len(parts) - 2):
        if parts[idx] == "pairs" and parts[idx + 2] == "scored":
            b_hash = (str((ctx.params or {}).get("blocking_hash") or "") if ctx is not None else "") or parts[idx + 1]
            cache_dir = cache_dir or (Path(*parts[:idx]) / "cache" if idx >= 1 else None)
            if v_sub := next(
                (pt for pt in parts[idx + 3 : -1] if pt.startswith("v") and pt[1:].isascii() and pt[1:].isdigit()), None
            ):
                v_tag = v_sub
            return cache_dir, b_hash, v_tag
    return cache_dir, hashlib.sha256(",".join(p.as_posix() for p in p_paths).encode()).hexdigest()[:16], v_tag


def _maybe_cache_edges_above_min(
    con: duckdb.DuckDBPyConnection,
    edge_sql: str,
    p_paths: list[Path],
    threshold_match_weight: float,
    ctx: JobContext | None,
) -> str:
    if not p_paths or float(threshold_match_weight) < -2.0:
        return edge_sql
    cache_dir, b_hash, v_tag = _resolve_edges_cache_key(p_paths, ctx)
    src_mtime = max((p.stat().st_mtime for p in p_paths if p.exists()), default=0.0)
    try:
        if cache_dir is not None and src_mtime > 0.0:
            ec = cache_dir / f"edges_{b_hash}_{v_tag}_above_min.parquet"
            if not ec.is_file() or ec.stat().st_mtime < src_mtime:
                su.copy_parquet_atomic(con, f"{edge_sql} WHERE COALESCE(match_weight, 0.0) >= -2.0", ec)
            return su.project_select_sql(con, f"read_parquet({su.sql_str(ec)})", is_table=False)
    except Exception as exc:
        if type(exc).__name__ in ("JobCancelledException", "InterruptException") or (
            ctx is not None and ctx.is_cancelled()
        ):
            raise
    return edge_sql


def _clustering_source_canon_map(
    con: duckdb.DuckDBPyConnection, cand_tbls: Sequence[str], cfg: Mapping[str, Any] | None
) -> tuple[dict[str, str], dict[str, str]]:
    tbl_src_map = {tbl.lower(): src for src, tbl in _resolve_cfg_input_tables(con, cfg).items() if tbl}
    eff_canon: dict[str, str] = {}
    for tbl in cand_tbls:
        if not tbl:
            continue
        raw_src = _strip_src_pfx(tbl_src_map.get(tbl.lower()) or tbl)
        eff_canon[raw_src.lower()] = raw_src
        eff_canon[_strip_src_pfx(tbl).lower()] = raw_src
    eff_canon.update(_configured_source_canon_map(cfg))
    return tbl_src_map, eff_canon


def _build_all_nodes_sql(
    con: duckdb.DuckDBPyConnection, cand_tbls: list[str], edge_sql: str | None, cfg: Mapping[str, Any] | None = None
) -> tuple[str | None, bool, bool]:
    has_ms, edge_has_src, edge_cols, parts = len(cand_tbls) > 1, False, list[str](), list[str]()
    with contextlib.suppress(Exception):
        if edge_sql is not None:
            edge_cols = [str(c[0]) for c in con.execute(f"DESCRIBE ({edge_sql})").fetchall()]
            edge_has_src = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c in edge_cols}
            if (
                has_ms
                and not edge_has_src
                and (cr := con.execute(f"SELECT COUNT(*) FROM (SELECT 1 FROM ({edge_sql}) LIMIT 1)").fetchone())  # noqa: S608
                and int(cr[0]) > 0
            ):
                has_ms = False
    tbl_src_map, eff_canon = _clustering_source_canon_map(con, cand_tbls, cfg)
    for tbl in cand_tbls:
        with contextlib.suppress(Exception):
            raw_src = _strip_src_pfx(tbl_src_map.get(tbl.lower()) or tbl)
            canon = eff_canon.get(raw_src.lower(), raw_src)
            q_uid = su.escape_identifier(su.resolve_unique_id_col(con, tbl, source_name=canon, cfg=cfg))
            q_tbl = su.escape_identifier(tbl)
            parts.append(
                f"SELECT DISTINCT {_qualify_uid_sql(q_uid, su.sql_str(canon), eff_canon)} AS unique_id FROM {q_tbl}"  # noqa: S608
                if has_ms
                else f"SELECT DISTINCT {q_uid} AS unique_id FROM {q_tbl}"  # noqa: S608
            )
    if not parts and edge_sql is not None and (not has_ms or edge_has_src):
        pref_uid = _preferred_pair_uid(cfg)
        q_el = su.escape_identifier(
            su.resolve_pair_id_col(edge_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l"
        )
        q_er = su.escape_identifier(
            su.resolve_pair_id_col(edge_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r"
        )
        el, er = (
            (
                _qualify_uid_sql(q_el, "source_dataset_l", eff_canon),
                _qualify_uid_sql(q_er, "source_dataset_r", eff_canon),
            )
            if has_ms
            else (q_el, q_er)
        )
        parts.append(f"SELECT {el} AS unique_id FROM ({edge_sql}) UNION SELECT {er} AS unique_id FROM ({edge_sql})")  # noqa: S608
    return (" UNION ".join(parts) if parts else None), has_ms, edge_has_src


def _replace_view_atomic(con: duckdb.DuckDBPyConnection, name: str, select_sql: str) -> None:
    clean = su.unquote_identifier(name)
    q_name = su.escape_identifier(clean)
    if (
        con.execute(
            "SELECT 1 FROM duckdb_tables() WHERE schema_name = 'main' AND table_name = ? LIMIT 1", [clean]
        ).fetchone()
        is not None
    ):
        con.execute(f"DROP TABLE IF EXISTS {q_name}")
    con.execute(f"CREATE OR REPLACE VIEW {q_name} AS {select_sql}")


def _materialize_cluster_output(
    con: duckdb.DuckDBPyConnection, output_table: str, select_sql: str, ctx: JobContext | None
) -> None:
    q_out = su.escape_identifier(output_table)
    is_job_stage = output_table.startswith("_fused_job_clusters_")
    if (
        ctx is not None
        and not getattr(ctx.store, "in_memory", True)
        and (is_job_stage or not output_table.startswith("_fused_"))
    ):
        old_pq = _stage_parquet_path(con, ctx.store, output_table)
        stage_dir = Path(getattr(ctx.store, "temp_dir", ctx.store.project_dir / "temp"))
        stage_pq = stage_dir / f"_fused_clusters_{su.unquote_identifier(output_table)}_{uuid.uuid4().hex[:8]}.parquet"
        if hasattr(ctx, "register_temp_file"):
            ctx.register_temp_file(stage_pq)
        su.copy_parquet_atomic(con, select_sql, stage_pq)
        view_sql = f"SELECT cluster_id, unique_id FROM read_parquet({su.sql_str(stage_pq.resolve())})"  # noqa: S608
        if is_job_stage:
            con.execute(f"CREATE OR REPLACE TEMP VIEW {q_out} AS {view_sql}")
        else:
            _replace_view_atomic(con, output_table, view_sql)
        if old_pq is not None and old_pq != stage_pq.resolve():
            with contextlib.suppress(OSError):
                old_pq.unlink(missing_ok=True)
        return
    su.drop_rel(con, output_table)
    con.execute(f"CREATE OR REPLACE {'TEMP TABLE' if is_job_stage else 'TABLE'} {q_out} AS {select_sql}")


def _parse_holdout_pair_token(raw_tok: str, known_srcs: set[str]) -> tuple[str, str, str, str] | None:
    is_triple = ":::" in raw_tok
    p = raw_tok.split(":::", 3) if is_triple else raw_tok.split(":")
    if len(p) == 4 and p[1] and p[3]:
        return (p[0] or "default", p[1], p[2] or "default", p[3])
    if not is_triple and len(p) == 2 and p[0] and p[1] and p[0].lower() not in known_srcs:
        return ("default", p[0], "default", p[1])
    return None


def _collect_holdout_round_quarantine(
    session: Any, ho_ls_ids: set[str], known_srcs: set[str]
) -> tuple[set[str], list[tuple[str, str, str, str]]]:
    ho_rids: set[str] = set()
    tok_pairs: list[tuple[str, str, str, str]] = []
    for rr in session.scalars(select(ReviewRound)).all():
        md = rr.metrics_delta_json if isinstance(rr.metrics_delta_json, Mapping) else {}
        if rr.label_set_id not in ho_ls_ids and md.get("kind") != "holdout_4band":
            continue
        ho_rids.add(str(rr.id))
        if rr.status == "aborted":
            continue
        pb = md.get("pair_band")
        for tok in [*(rr.record_ids_json or ()), *(pb.keys() if isinstance(pb, Mapping) else ())]:
            if parsed := _parse_holdout_pair_token(str(tok), known_srcs):
                tok_pairs.append(parsed)
    return ho_rids, tok_pairs


def _load_mlcl_label_rows(store: Any, known_srcs: set[str]) -> list[tuple[str, str, str, str, float, bool]]:
    if store is None or not hasattr(store, "get_sqlite_session"):
        return []
    with store.get_sqlite_session() as session:
        raw_rows = session.execute(
            text(
                "SELECT lc.src_l, lc.uid_l, lc.src_r, lc.uid_r, lc.clerical_match_score, "
                "LOWER(COALESCE(ls.kind, '')) AS ls_kind, lc.round_id "
                "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
                "WHERE lc.clerical_match_score IN (0.0, 1.0) "
                "ORDER BY lc.created_at DESC, lc.id DESC"
            )
        ).all()
        if not raw_rows:
            return []
        ho_ls_ids = {
            str(ls_id)
            for ls_id in session.scalars(select(LabelSet.id).where(text("LOWER(COALESCE(kind, '')) = 'holdout'"))).all()
        }
        ho_rids, tok_pairs = _collect_holdout_round_quarantine(session, ho_ls_ids, known_srcs)
        ho_lbl_rows = session.execute(
            text(
                "SELECT lc.src_l, lc.uid_l, lc.src_r, lc.uid_r, lc.round_id, LOWER(COALESCE(ls.kind, '')) "
                "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
                "WHERE LOWER(COALESCE(ls.kind, '')) = 'holdout' OR lc.round_id IS NOT NULL"
            )
        ).all()
    out = [
        (
            str(sl or ""),
            str(ul or ""),
            str(sr or ""),
            str(ur or ""),
            float(sc_v),
            str(lk) == "holdout" or (rid is not None and str(rid) in ho_rids),
        )
        for sl, ul, sr, ur, sc_v, lk, rid in raw_rows
    ]
    for sl, ul, sr, ur, rid, lk in ho_lbl_rows:
        if str(lk) == "holdout" or (rid is not None and str(rid) in ho_rids):
            out.append((str(sl or ""), str(ul or ""), str(sr or ""), str(ur or ""), -1.0, True))
    out.extend((sl, ul, sr, ur, -1.0, True) for sl, ul, sr, ur in tok_pairs)
    return out


def _canon_label_endpoint(uid: str, src: str, eff_canon: Mapping[str, str], *, has_ms: bool) -> tuple[str, str]:
    raw_s = _strip_src_pfx(src.strip())
    canon_s = eff_canon.get(raw_s.lower(), raw_s) if (raw_s and raw_s.lower() != "default") else ""
    u = uid.strip()
    if ":" in u:
        pfx, rest = u.split(":", 1)
        p_clean = _strip_src_pfx(pfx.strip())
        p_canon = eff_canon.get(p_clean.lower(), p_clean)
        if canon_s and p_canon.lower() == canon_s.lower():
            u = rest
        elif not canon_s and p_clean.lower() in eff_canon:
            canon_s, u = eff_canon[p_clean.lower()], rest
    key = f"{canon_s}:{u}" if (has_ms and canon_s) else u
    return key, canon_s.lower()


def _split_mlcl_pairs(
    rows: Sequence[tuple[str, str, str, str, float, bool]],
    eff_canon: Mapping[str, str],
    *,
    has_ms: bool,
    require_cross_src: bool,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    parsed = [
        (
            *_canon_label_endpoint(ul, sl, eff_canon, has_ms=has_ms),
            *_canon_label_endpoint(ur, sr, eff_canon, has_ms=has_ms),
            sc_v,
            is_ho,
        )
        for sl, ul, sr, ur, sc_v, is_ho in rows
    ]
    ho_pairs = {(kl, kr) if kl <= kr else (kr, kl) for kl, _, kr, _, _, is_ho in parsed if is_ho}
    seen: set[tuple[str, str]] = set()
    cl_pairs: list[tuple[str, str]] = []
    ml_pairs: list[tuple[str, str]] = []
    for kl, sl, kr, sr, sc_v, is_ho in parsed:
        pair = (kl, kr) if kl <= kr else (kr, kl)
        if is_ho or kl == kr or pair in ho_pairs or pair in seen:
            continue
        seen.add(pair)
        if sc_v == 0.0:
            cl_pairs.append(pair)
        elif sc_v == 1.0 and (not require_cross_src or (sl != sr and bool(sl) and bool(sr))):
            ml_pairs.append(pair)
    return cl_pairs, ml_pairs


def resolve_store_mlcl_pairs(
    store: Any, eff_canon: Mapping[str, str], *, has_ms: bool, use_sbl: bool, eff_cfg: Mapping[str, Any] | None
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    known_srcs = {k.lower() for k in eff_canon} | {v.lower() for v in eff_canon.values()} | {"default"}
    if store is None or not (rows := _load_mlcl_label_rows(store, known_srcs)):
        return [], []
    require_cross = has_ms and (
        use_sbl or su.normalize_link_mode((eff_cfg or {}).get("link_mode"), default="") in ("link", "link_only")
    )
    return _split_mlcl_pairs(rows, eff_canon, has_ms=has_ms, require_cross_src=require_cross)


def _resolve_human_mlcl_pairs(
    ctx: JobContext | None,
    eff_canon: Mapping[str, str],
    *,
    has_ms: bool,
    use_sbl: bool,
    eff_cfg: Mapping[str, Any] | None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    return resolve_store_mlcl_pairs(
        ctx.store if ctx is not None else None, eff_canon, has_ms=has_ms, use_sbl=use_sbl, eff_cfg=eff_cfg
    )


def _apply_human_mlcl_constraints(
    con: duckdb.DuckDBPyConnection,
    ctx: JobContext | None,
    all_nodes_sql: str | None,
    eff_canon: Mapping[str, str],
    threshold_match_weight: float,
    *,
    has_ms: bool,
    use_sbl: bool,
    eff_cfg: Mapping[str, Any] | None,
) -> None:
    cl_pairs, ml_pairs = _resolve_human_mlcl_pairs(ctx, eff_canon, has_ms=has_ms, use_sbl=use_sbl, eff_cfg=eff_cfg)
    del_pairs = cl_pairs + ml_pairs
    if not del_pairs:
        return
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    tok = uuid.uuid4().hex[:8]
    del_tbl, ml_tbl = f"_fused_mlcl_del_{tok}", f"_fused_mlcl_ml_{tok}"
    raw_con.register(
        del_tbl,
        pa.table(
            {
                "u": pa.array([u for u, _ in del_pairs], type=pa.string()),
                "v": pa.array([v for _, v in del_pairs], type=pa.string()),
            }
        ),
    )
    if ml_pairs and all_nodes_sql:
        raw_con.register(
            ml_tbl,
            pa.table(
                {
                    "u": pa.array([u for u, _ in ml_pairs], type=pa.string()),
                    "v": pa.array([v for _, v in ml_pairs], type=pa.string()),
                }
            ),
        )
    try:
        con.execute(
            f'DELETE FROM _fused_clustering_edges e WHERE EXISTS (SELECT 1 FROM "{del_tbl}" c '  # noqa: S608
            "WHERE LEAST(CAST(e.unique_id_l AS VARCHAR), CAST(e.unique_id_r AS VARCHAR)) = c.u "
            "AND GREATEST(CAST(e.unique_id_l AS VARCHAR), CAST(e.unique_id_r AS VARCHAR)) = c.v)"
        )
        if ml_pairs and all_nodes_sql:
            edge_types = {
                str(r[0]).lower(): str(r[1]) for r in con.execute("DESCRIBE _fused_clustering_edges").fetchall()
            }
            lt, rt = edge_types.get("unique_id_l", "VARCHAR"), edge_types.get("unique_id_r", "VARCHAR")
            max_row = con.execute("SELECT COALESCE(MAX(match_weight), 0.0) FROM _fused_clustering_edges").fetchone()
            max_w = float(max_row[0] or 0.0) if max_row else 0.0
            tau = float(threshold_match_weight)
            ml_w = max(tau, 2.0 * max_w - tau, 0.0) + 1e5
            con.execute(
                "INSERT INTO _fused_clustering_edges (unique_id_l, unique_id_r, match_weight, match_probability) "  # noqa: S608
                f"WITH an AS ({all_nodes_sql}) SELECT TRY_CAST(al.unique_id AS {lt}), TRY_CAST(ar.unique_id AS {rt}), {ml_w}::DOUBLE, 1.0::DOUBLE "
                f'FROM "{ml_tbl}" m JOIN an al ON CAST(al.unique_id AS VARCHAR) = m.u JOIN an ar ON CAST(ar.unique_id AS VARCHAR) = m.v '
                f"WHERE TRY_CAST(al.unique_id AS {lt}) IS NOT NULL AND TRY_CAST(ar.unique_id AS {rt}) IS NOT NULL AND CAST(al.unique_id AS VARCHAR) != CAST(ar.unique_id AS VARCHAR)"
            )
    finally:
        with contextlib.suppress(Exception):
            raw_con.unregister(del_tbl)
        if ml_pairs and all_nodes_sql:
            with contextlib.suppress(Exception):
                raw_con.unregister(ml_tbl)


def _execute_correlation_clustering(
    con: duckdb.DuckDBPyConnection,
    output_table: str,
    all_nodes_sql: str | None,
    ctx: JobContext | None,
    *,
    threshold_match_weight: float,
    cl_pairs: Sequence[tuple[str, str]],
    ml_pairs: Sequence[tuple[str, str]],
    seed: int,
) -> None:
    stream_corr = (
        ctx is not None
        and not getattr(ctx.store, "in_memory", True)
        and (output_table.startswith("_fused_job_clusters_") or not output_table.startswith("_fused_"))
    )
    corr_target = "_fused_corr_out" if stream_corr else output_table
    su.drop_rel(con, corr_target)
    nodes_sql = (
        all_nodes_sql
        or "SELECT unique_id_l AS unique_id FROM _fused_clustering_edges UNION SELECT unique_id_r AS unique_id FROM _fused_clustering_edges"
    )
    con.execute(f"CREATE OR REPLACE TEMP TABLE _fused_corr_all_nodes AS {nodes_sql}")
    try:
        cluster_correlation_leiden(
            con=con,
            nodes_table="_fused_corr_all_nodes",
            edges_table="_fused_clustering_edges",
            output_table=corr_target,
            threshold_match_weight=threshold_match_weight,
            cannot_link_pairs=cl_pairs,
            must_link_pairs=ml_pairs,
            seed=seed,
        )
        if stream_corr:
            _materialize_cluster_output(con, output_table, 'SELECT cluster_id, unique_id FROM "_fused_corr_out"', ctx)
    finally:
        su.drop_rel(con, "_fused_corr_all_nodes")
        if stream_corr:
            su.drop_rel(con, "_fused_corr_out")


def _execute_clustering_mode(
    con: duckdb.DuckDBPyConnection,
    output_table: str,
    all_nodes_sql: str | None,
    use_single_best: bool,
    ties_method: str,
    ctx: JobContext | None,
    seed: int = 42,
    *,
    threshold_match_weight: float | None = None,
    has_ms: bool | None = None,
) -> None:
    if use_single_best:
        stream_sbl = (
            ctx is not None
            and not getattr(ctx.store, "in_memory", True)
            and (output_table.startswith("_fused_job_clusters_") or not output_table.startswith("_fused_"))
        )
        sbl_target = "_fused_sbl_out" if stream_sbl else output_table
        su.drop_rel(con, sbl_target)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE _fused_sbl_all_nodes AS {all_nodes_sql or 'SELECT unique_id_l AS unique_id FROM _fused_clustering_edges UNION SELECT unique_id_r AS unique_id FROM _fused_clustering_edges'}"  # noqa: S608
        )
        try:
            sc.cluster_single_best_links_standalone(
                con=con,
                nodes_table="_fused_sbl_all_nodes",
                edges_table="_fused_clustering_edges",
                output_table_name=sbl_target,
                ties_method=ties_method,
                seed=seed,
                threshold_match_weight=threshold_match_weight,
                is_multisource=has_ms,
            )
            if stream_sbl:
                _materialize_cluster_output(
                    con, output_table, 'SELECT cluster_id, unique_id FROM "_fused_sbl_out"', ctx
                )
        finally:
            su.drop_rel(con, "_fused_sbl_all_nodes")
            if stream_sbl:
                su.drop_rel(con, "_fused_sbl_out")
        return
    con.execute(
        "CREATE OR REPLACE TEMP TABLE _fused_active_edges_noself AS SELECT unique_id_l, unique_id_r FROM _fused_clustering_edges WHERE unique_id_l != unique_id_r; CREATE OR REPLACE TEMP TABLE _fused_active_nodes AS SELECT DISTINCT unique_id FROM (SELECT unique_id_l AS unique_id FROM _fused_active_edges_noself UNION ALL SELECT unique_id_r AS unique_id FROM _fused_active_edges_noself);"
    )
    if (act_row := con.execute("SELECT COUNT(*) FROM _fused_active_nodes").fetchone()) and int(act_row[0]) > 0:
        sc.cluster_active_nodes_standalone(
            con=con,
            active_nodes_table="_fused_active_nodes",
            active_edges_table="_fused_active_edges_noself",
            output_table_name="_fused_cc_nodes",
        )
        if ctx is not None:
            ctx.check_cancelled()
    else:
        con.execute("CREATE OR REPLACE TEMP TABLE _fused_cc_nodes (node_id VARCHAR, cluster_id VARCHAR)")
    select_sql = (
        f"WITH all_nodes AS ({all_nodes_sql}) SELECT c.cluster_id, c.node_id AS unique_id FROM _fused_cc_nodes c UNION ALL SELECT a.unique_id AS cluster_id, a.unique_id FROM all_nodes a LEFT JOIN _fused_cc_nodes c ON CAST(a.unique_id AS VARCHAR) = CAST(c.node_id AS VARCHAR) WHERE c.node_id IS NULL"  # noqa: S608
        if all_nodes_sql
        else "WITH pn AS (SELECT unique_id_l AS unique_id FROM _fused_clustering_edges UNION SELECT unique_id_r AS unique_id FROM _fused_clustering_edges) SELECT COALESCE(c.cluster_id, p.unique_id) AS cluster_id, p.unique_id FROM pn p LEFT JOIN _fused_cc_nodes c ON CAST(p.unique_id AS VARCHAR) = CAST(c.node_id AS VARCHAR)"
    )
    _materialize_cluster_output(con, output_table, select_sql, ctx)


def _dispatch_clustering_method(
    con: duckdb.DuckDBPyConnection,
    output_table: str,
    all_nodes_sql: str | None,
    eff_canon: Mapping[str, str],
    eff_cfg: Mapping[str, Any] | None,
    ctx: JobContext | None,
    *,
    use_corr: bool,
    use_sbl: bool,
    ties_method: str,
    threshold_match_weight: float,
    has_ms: bool,
) -> None:
    seed = su.resolve_project_seed(eff_cfg, (ctx.params or {}).get("seed") if ctx is not None and ctx.params else None)
    if use_corr:
        cl_pairs, ml_pairs = _resolve_human_mlcl_pairs(ctx, eff_canon, has_ms=has_ms, use_sbl=False, eff_cfg=eff_cfg)
        if ctx is not None:
            ctx.check_cancelled()
        _execute_correlation_clustering(
            con,
            output_table,
            all_nodes_sql,
            ctx,
            threshold_match_weight=threshold_match_weight,
            cl_pairs=cl_pairs,
            ml_pairs=ml_pairs,
            seed=seed,
        )
        return
    _apply_human_mlcl_constraints(
        con, ctx, all_nodes_sql, eff_canon, threshold_match_weight, has_ms=has_ms, use_sbl=use_sbl, eff_cfg=eff_cfg
    )
    if ctx is not None:
        ctx.check_cancelled()
    _execute_clustering_mode(
        con,
        output_table,
        all_nodes_sql,
        use_sbl,
        ties_method,
        ctx,
        seed=seed,
        threshold_match_weight=threshold_match_weight,
        has_ms=has_ms,
    )


def _is_stale_scored_pairs_view(con: duckdb.DuckDBPyConnection, active_hash: str) -> bool:
    if not active_hash:
        return False
    row = con.execute(
        "SELECT sql FROM duckdb_views() WHERE schema_name = 'main' AND view_name = 'scored_pairs' LIMIT 1"
    ).fetchone()
    if not row or not row[0]:
        return False
    v_sql = str(row[0]).replace("\\", "/")
    return "/pairs/" in v_sql and f"/pairs/{active_hash}/" not in v_sql


def cluster_predictions(
    con: duckdb.DuckDBPyConnection,
    scored_dir: Path | Sequence[Path | str] | str | None = None,
    threshold_match_weight: float = 0.0,
    output_table: str = "clusters",
    method: str = "connected_components",
    single_best_links: bool = False,
    input_tables: Sequence[str] | str | None = None,
    ctx: JobContext | None = None,
    scored_table: str | None = None,
    ties_method: str = "lowest_id",
    cfg: Mapping[str, Any] | None = None,
) -> ClusterSummary:
    if ctx is not None:
        ctx.check_cancelled()
    eff_cfg = (
        cfg
        if cfg is not None
        else (ctx.store.read_config() if (ctx is not None and hasattr(ctx.store, "read_config")) else None)
    )
    use_sbl = single_best_links or method.lower() == "single_best_links"
    use_corr = not use_sbl and method.lower() == "correlation_clustering"
    method_label = (
        "single_best_links" if use_sbl else ("correlation_clustering" if use_corr else "connected_components")
    )
    act_h = str((eff_cfg or {}).get("active_blocking_hash") or "").strip()
    edge_sql: str | None
    p_paths: list[Path]
    if (
        scored_dir is None
        and scored_table is None
        and ctx is not None
        and not getattr(ctx.store, "in_memory", True)
        and _is_stale_scored_pairs_view(con, act_h)
    ):
        edge_sql, p_paths = None, []
    else:
        edge_sql, p_paths = _resolve_edge_source(con, scored_dir, scored_table)
    if edge_sql is not None and p_paths and not use_corr:
        edge_sql = _maybe_cache_edges_above_min(con, edge_sql, p_paths, threshold_match_weight, ctx)
    cand_tbls = _discover_entity_input_tables(con, input_tables, ctx, cfg=eff_cfg)
    all_nodes_sql, has_ms, edge_has_src = _build_all_nodes_sql(con, cand_tbls, edge_sql, cfg=eff_cfg)
    q_out = su.escape_identifier(output_table)
    if edge_sql is None:
        if all_nodes_sql:
            _materialize_cluster_output(
                con,
                output_table,
                f"WITH an AS ({all_nodes_sql}) SELECT unique_id AS cluster_id, unique_id FROM an",  # noqa: S608
                ctx,
            )
            rc = int((con.execute(f"SELECT COUNT(*) FROM {q_out}").fetchone() or (0,))[0])  # noqa: S608
            return ClusterSummary(output_table, rc, rc, 0, 1 if rc > 0 else 0, rc, method_label)
        su.drop_rel(con, output_table)
        con.execute(f"CREATE OR REPLACE TABLE {q_out} (cluster_id VARCHAR, unique_id BIGINT)")
        return ClusterSummary(output_table, 0, 0, 0, 0, 0, method_label)
    _, eff_canon = _clustering_source_canon_map(con, cand_tbls, eff_cfg)
    edge_cols = [str(c[0]) for c in con.execute(f"DESCRIBE ({edge_sql})").fetchall()]
    pref_uid = _preferred_pair_uid(eff_cfg)
    q_el = su.escape_identifier(
        su.resolve_pair_id_col(edge_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l"
    )
    q_er = su.escape_identifier(
        su.resolve_pair_id_col(edge_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r"
    )
    ul, ur = (
        (_qualify_uid_sql(q_el, "source_dataset_l", eff_canon), _qualify_uid_sql(q_er, "source_dataset_r", eff_canon))
        if (has_ms and edge_has_src)
        else (q_el, q_er)
    )
    sbl_cross = (
        f" AND {su.canon_src_sql('source_dataset_l', eff_canon)} != {su.canon_src_sql('source_dataset_r', eff_canon)}"
        if (use_sbl and has_ms and edge_has_src)
        else ""
    )
    mp_sel = (
        "COALESCE(match_probability, 1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0))))"
        if "match_probability" in {c.lower() for c in edge_cols}
        else "1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0)))"
    )
    where_sql = "" if use_corr else f" WHERE COALESCE(match_weight, 0.0) >= {float(threshold_match_weight)}{sbl_cross}"
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _fused_clustering_edges AS WITH se AS ({edge_sql}) SELECT {ul} AS unique_id_l, {ur} AS unique_id_r, COALESCE(match_weight, 0.0) AS match_weight, {mp_sel} AS match_probability FROM se{where_sql}"  # noqa: S608
    )
    try:
        _dispatch_clustering_method(
            con,
            output_table,
            all_nodes_sql,
            eff_canon,
            eff_cfg,
            ctx,
            use_corr=use_corr,
            use_sbl=use_sbl,
            ties_method=ties_method,
            threshold_match_weight=threshold_match_weight,
            has_ms=has_ms,
        )
    finally:
        for t in ("_fused_clustering_edges", "_fused_active_edges_noself", "_fused_active_nodes", "_fused_cc_nodes"):
            su.drop_rel(con, t)
    s = summarize_cluster_sizes(con, output_table)
    return ClusterSummary(
        output_table,
        s["total_clusters"],
        s["singletons"],
        s["multi_record_clusters"],
        s["max_cluster_size"],
        s["total_records"],
        method_label,
    )


def _resolve_store_model_version(store: Any, cfg: Mapping[str, Any] | None = None) -> str | None:
    with contextlib.suppress(Exception):
        if callable(gm := getattr(store, "get_active_or_latest_model", None)):
            if (mv := gm()) is not None and mv.version:
                return str(mv.version)
        elif hasattr(store, "get_sqlite_session"):
            with store.get_sqlite_session() as session:
                if (mv := resolve_model_version(session, None, fallback_active=True)) is not None and mv.version:
                    return str(mv.version)
    if cfg and (av := str(cfg.get("active_model_version") or "").strip()):
        return canonical_model_version_id(av)
    return None


def _matched_version_part(files: Sequence[Path], root: Path, v_tags: set[str]) -> str | None:
    for f in files:
        for pt in f.relative_to(root).parts[:-1]:
            if pt in v_tags and re.match(r"^v\d+$", pt):
                return pt
    return None


def _scope_versioned_parquets(
    c_pqs: list[Path], root: Path, v_tags: set[str], req_ver: Any, model_version: str
) -> tuple[list[Path], str]:
    v_sc = [f for f in c_pqs if not v_tags.isdisjoint(f.relative_to(root).parts[:-1])]
    if not v_sc:
        return c_pqs, model_version
    if not req_ver and (mv := _matched_version_part(v_sc, root, v_tags)):
        model_version = mv
    return v_sc, model_version


def _latest_scored_version_files(
    all_sc: list[Path], sc_root: Path, v_tags: set[str], params: dict[str, Any], model_version: str
) -> tuple[list[Path], str]:
    if any(not v_tags.isdisjoint(f.relative_to(sc_root).parts[:-1]) for f in all_sc):
        return _scope_versioned_parquets(all_sc, sc_root, v_tags, params.get("model_version"), model_version)
    v_map: dict[str, list[Path]] = {}
    for f in all_sc:
        if hit := next((pt for pt in f.relative_to(sc_root).parts[:-1] if re.match(r"^v\d+$", pt)), None):
            v_map.setdefault(hit, []).append(f)
    if not v_map:
        return all_sc, model_version
    latest_v = max(v_map, key=lambda t: int(m.group(0)) if (m := re.search(r"\d+", t)) else -1)
    if not params.get("model_version"):
        model_version = latest_v
    return v_map[latest_v], model_version


def _discover_custom_scored_dir(
    custom_dir: Any, v_tags: set[str], req_ver: Any, model_version: str
) -> tuple[list[Path] | None, str]:
    cd = Path(custom_dir)
    if not cd.is_dir():
        return ([cd] if cd.is_file() and su.is_valid_parquet(cd) else None), model_version
    if not (c_pqs := _valid_parquet_paths([cd])):
        return None, model_version
    return _scope_versioned_parquets(c_pqs, cd, v_tags, req_ver, model_version)


def _discover_pairs_root_scored(
    pairs_root: Path, cfg: Mapping[str, Any], v_tags: set[str], params: dict[str, Any], model_version: str
) -> tuple[list[Path] | None, str]:
    act_h = str(cfg.get("active_blocking_hash") or "").strip()
    if act_h:
        act_dir = pairs_root / act_h / "scored"
        if not act_dir.is_dir():
            return None, model_version
        sc_root = act_dir
        raw_glob = act_dir.glob("**/*.parquet")
    else:
        sc_root = pairs_root
        raw_glob = pairs_root.glob("**/scored/**/*.parquet")
    if not (all_sc := _filter_valid_parquet_iter(raw_glob)):
        return None, model_version
    return _latest_scored_version_files(all_sc, sc_root, v_tags, params, model_version)


def _discover_job_scored_input(
    ctx: JobContext, cfg: dict[str, Any], params: dict[str, Any], model_version: str
) -> tuple[list[Path] | None, str]:
    base_dir: Path | None = (
        getattr(ctx.store, "_in_memory_base_dir", None)
        if getattr(ctx.store, "in_memory", False)
        else getattr(ctx.store, "project_dir", None)
    )
    pairs_root: Path | None = (base_dir / "pairs") if base_dir is not None else None
    req_ver = params.get("model_version")
    resolved_ver = (
        str(req_ver)
        if req_ver
        else (
            _resolve_store_model_version(ctx.store, cfg)
            or (model_version if model_version and model_version != "v0001" else None)
        )
    )
    model_version = resolved_ver or model_version or "v0001"
    v_tags = {canonical_model_version_id(v) for v in version_variants(resolved_ver)} if resolved_ver else set()
    scored_input: list[Path] | None = None
    if custom_dir := (
        params.get("scored_pairs_dir")
        or params.get("scored_dir")
        or cfg.get("scored_pairs_dir")
        or cfg.get("scored_dir")
    ):
        scored_input, model_version = _discover_custom_scored_dir(custom_dir, v_tags, req_ver, model_version)
    if scored_input is None and pairs_root is not None and pairs_root.is_dir():
        scored_input, model_version = _discover_pairs_root_scored(pairs_root, cfg, v_tags, params, model_version)
    return scored_input, model_version


def _auto_tune_cluster_threshold(  # noqa: C901  # ponytail: split when next touched
    con: duckdb.DuckDBPyConnection,
    ctx: JobContext,
    scored_input: list[Path] | None,
    threshold: float,
    method: str,
    ties_method: str,
    input_tables_list: list[str] | None,
    is_link_only: bool,
    *,
    output_table: str = "clusters",
) -> tuple[float, ClusterSummary | None]:
    summary: ClusterSummary | None = None
    try:
        eval_tbl: str | None = None
        if scored_input:
            con.execute(
                f'CREATE OR REPLACE TEMP VIEW "_fused_scored_eval" AS {su.project_select_sql(con, f"read_parquet([{', '.join(su.sql_str(p) for p in scored_input)}], union_by_name=true)", is_table=False)}'
            )
            eval_tbl = "_fused_scored_eval"
        elif su.table_exists(con, "scored_pairs"):
            eval_tbl = "scored_pairs"
        cfg = ctx.store.read_config() if hasattr(ctx.store, "read_config") else None
        root_tc = (ctx.params or {}).get("truth_col") or (ctx.params or {}).get("truth_column")
        if (
            eval_tbl
            and (truth_info := resolve_truth_table_and_col(con, ctx.store, truth_col=root_tc, cfg=cfg)) is not None
        ):
            t_tbl, _, t_col = truth_info
            eff_lt = (
                "link_only"
                if is_link_only
                else (
                    su.resolve_link_type(
                        dict(cfg),
                        max(
                            1,
                            len(input_tables_list or ())
                            or len(su.resolve_input_tables(con, cfg))
                            or len(cfg.get("sources") or ())
                            or 2,
                        ),
                    )
                    if isinstance(cfg, Mapping) and cfg.get("link_mode")
                    else None
                )
            )
            opt_tw = float(
                compute_pairwise_truth_metrics(
                    con, eval_tbl, t_tbl, t_col, threshold_weight=threshold, link_type=eff_lt, cfg=cfg
                ).get("optimal_threshold_weight", threshold)
            )
            if is_link_only or su.count_table_rows(con, t_tbl, ctx.store) > 25_000:
                threshold = opt_tw
            else:
                best_b3, best_cut = -1.0, opt_tw
                for c_tw in (opt_tw, opt_tw + 1.0, opt_tw + 2.0, opt_tw + 3.0):
                    pr = cluster_predictions(
                        con=con,
                        scored_dir=scored_input,
                        threshold_match_weight=c_tw,
                        output_table="_fused_cluster_probe",
                        method=method,
                        ties_method=ties_method,
                        input_tables=input_tables_list,
                        ctx=ctx,
                        cfg=cfg,
                    )
                    if (
                        b3_f1 := compute_bcubed_metrics(con, "_fused_cluster_probe", t_tbl, t_col, cfg=cfg)["b3_f1"]
                    ) > best_b3:
                        best_b3, best_cut, summary = b3_f1, c_tw, pr
                        _materialize_cluster_output(
                            con, output_table, 'SELECT cluster_id, unique_id FROM "_fused_cluster_probe"', ctx
                        )
                threshold = best_cut
    except Exception as exc:
        if type(exc).__name__ in ("JobCancelledException", "InterruptException") or ctx.is_cancelled():
            raise
        summary = None
        logger.warning("Auto-threshold tuning failed, falling back to threshold=%s: %s", threshold, exc)
    finally:
        for t in ("_fused_cluster_probe", "_fused_scored_eval"):
            su.drop_rel(con, t)
    return threshold, summary


def run_cluster_job(ctx: JobContext) -> None:
    ctx.check_cancelled()
    params = ctx.params or {}
    t_val = (
        params.get("threshold") if params.get("threshold") is not None else params.get("threshold_match_weight", 0.0)
    )
    threshold, ties_method = float(t_val if t_val is not None else 0.0), str(params.get("ties_method", "lowest_id"))
    ctx.report_progress(0, 100, eta_s=10)
    ctx.check_cancelled()
    con = ctx.get_duckdb_cursor()
    work_tbl = f"_fused_job_clusters_{uuid.uuid4().hex[:8]}"
    try:
        cfg = ctx.store.read_config() if hasattr(ctx.store, "read_config") else {}
        req_mv = params.get("model_version")
        model_version = str(req_mv) if req_mv else (_resolve_store_model_version(ctx.store, cfg) or "v0001")
        scored_input, model_version = _discover_job_scored_input(ctx, cfg, params, model_version)
        t0, in_list = (
            time.perf_counter(),
            (list(in_map.values()) if (in_map := su.resolve_input_tables(con, cfg)) else None),
        )
        is_link_only = su.resolve_link_type(cfg or {}, len(in_list or ())) == "link_only"
        method = (
            str(params["method"])
            if params.get("method")
            else ("single_best_links" if is_link_only else "connected_components")
        )
        should_auto = (
            bool(af)
            if (af := params.get("auto_threshold")) is not None
            else params.get("threshold") is None and params.get("threshold_match_weight") is None
        )
        threshold, summary = (
            _auto_tune_cluster_threshold(
                con, ctx, scored_input, threshold, method, ties_method, in_list, is_link_only, output_table=work_tbl
            )
            if should_auto
            else (threshold, None)
        )
        if summary is None or not su.table_exists(con, work_tbl):
            summary = cluster_predictions(
                con=con,
                scored_dir=scored_input,
                threshold_match_weight=threshold,
                output_table=work_tbl,
                method=method,
                ties_method=ties_method,
                input_tables=in_list,
                ctx=ctx,
                cfg=cfg,
            )
        ctx.record_checkpoint(
            "cluster", "0", "clusters", summary.total_clusters, int((time.perf_counter() - t0) * 1000)
        )
        ctx.report_progress(50, 100, eta_s=5)
        ctx.check_cancelled()
        t1 = time.perf_counter()
        root_tc = (
            params.get("truth_col") or params.get("truth_column") or cfg.get("truth_col") or cfg.get("truth_column")
        )
        hb_raw = params.get("hairball_node_cutoff")
        hb_cutoff = int(hb_raw) if hb_raw is not None else HAIRBALL_NODE_LIMIT
        metrics = compute_cluster_graph_metrics(
            con=con,
            clusters_table=work_tbl,
            scored_dir=scored_input,
            threshold_match_weight=threshold,
            truth_col=root_tc,
            hairball_node_cutoff=hb_cutoff,
            cfg=cfg,
        )
        ctx.record_checkpoint(
            "graph_metrics", "0", "metrics", metrics.total_clusters, int((time.perf_counter() - t1) * 1000)
        )
        ctx.report_progress(80, 100, eta_s=2)
        ctx.check_cancelled()
        t2 = time.perf_counter()
        persist_clusters(
            store=ctx.store,
            model_version=model_version,
            clusters_table=work_tbl,
            metrics=metrics,
            con=con,
            threshold_weight=threshold,
            hairball_node_cutoff=hb_cutoff,
            method=summary.method,
        )
        ctx.record_checkpoint(
            "persist", "0", f"clusters_{model_version}", summary.total_clusters, int((time.perf_counter() - t2) * 1000)
        )
        ctx.report_progress(100, 100, eta_s=0)
    finally:
        with contextlib.suppress(Exception):
            su.drop_rel(con, work_tbl)
        con.close()
