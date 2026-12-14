"""Preflight threshold and resource estimation helpers for the predict router."""

from __future__ import annotations

import contextlib
import math
import shutil
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
from fastapi import status

from fused_engine.api.deps import prob
from fused_engine.blocking import extract_rule_sql, is_rule_enabled
from fused_engine.predict import estimate_predict_resources
from fused_engine.schemas import PreflightRequest, PreflightResponse
from fused_engine.sqlutil import (
    count_table_rows,
    describe_cols,
    escape_identifier,
    preferred_uid_from_cfg,
    resolve_input_tables,
    resolve_link_type,
    resolve_pair_id_col,
)
from fused_engine.storage.models import version_variants

if TYPE_CHECKING:
    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.store import ProjectStore

_PREFLIGHT_EXACT_EDGE_LIMIT = 500_000
_BULK_SCORE_FLOOR_WARNING = (
    "Bulk scoring prunes pairs below -4.0; re-run Predict & Cluster at this threshold for exact counts."
)
_PREFLIGHT_LOCK = threading.Lock()
_ACTIVE_PREFLIGHT_CURSORS: dict[int, Any] = {}


def _pkg_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("fused_engine.api.routers.predict")
    return getattr(pkg, name, default) if pkg is not None else default


def _swap_preflight_cursor(store_key: int, con: DuckCon) -> None:
    with _PREFLIGHT_LOCK:
        prev = _ACTIVE_PREFLIGHT_CURSORS.get(store_key)
        _ACTIVE_PREFLIGHT_CURSORS[store_key] = con
    if prev is not None and prev is not con:
        with contextlib.suppress(Exception):
            prev.interrupt()


def _release_preflight_cursor(store_key: int, con: DuckCon) -> None:
    with _PREFLIGHT_LOCK:
        if _ACTIVE_PREFLIGHT_CURSORS.get(store_key) is con:
            _ACTIVE_PREFLIGHT_CURSORS.pop(store_key, None)


def _check_finite(val: float | None, code: str, label: str, *, prob_bounds: bool = False) -> None:
    if val is not None and (math.isnan(val) or math.isinf(val) or (prob_bounds and not (0.0 <= val <= 1.0))):
        raise prob(
            status.HTTP_400_BAD_REQUEST, code, f"Invalid {label} '{val}'.", f"Provide a valid finite value for {label}."
        )


def _disk_free_bytes(store: ProjectStore) -> int:
    check_path = store.project_dir if (not store.in_memory and store.project_dir.exists()) else Path.cwd()
    shutil_mod = _pkg_attr("shutil", shutil)
    with contextlib.suppress(Exception):
        u: Any = shutil_mod.disk_usage(check_path)
        return int(u.free if hasattr(u, "free") else (u[2] if isinstance(u, (tuple, list)) and len(u) >= 3 else u))
    return 10 * 1024 * 1024 * 1024


def _scored_endpoint_sql(con: DuckCon, scored_tbl: str, cfg: dict[str, Any]) -> tuple[str, str, str]:
    quoted = escape_identifier(scored_tbl)
    pref_uid = preferred_uid_from_cfg(cfg)
    s_col_list = describe_cols(con, scored_tbl)
    s_lmap = {c.lower(): c for c in s_col_list}
    q_l = escape_identifier(
        resolve_pair_id_col(s_col_list, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l"
    )
    q_r = escape_identifier(
        resolve_pair_id_col(s_col_list, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r"
    )
    if "source_dataset_l" in s_lmap and "source_dataset_r" in s_lmap:
        sl, sr = escape_identifier(s_lmap["source_dataset_l"]), escape_identifier(s_lmap["source_dataset_r"])
        uid_l = f"CASE WHEN {sl} IS NOT NULL THEN CAST({sl} AS VARCHAR) || ':' || CAST({q_l} AS VARCHAR) ELSE CAST({q_l} AS VARCHAR) END"
        uid_r = f"CASE WHEN {sr} IS NOT NULL THEN CAST({sr} AS VARCHAR) || ':' || CAST({q_r} AS VARCHAR) ELSE CAST({q_r} AS VARCHAR) END"
    else:
        uid_l, uid_r = f"CAST({q_l} AS VARCHAR)", f"CAST({q_r} AS VARCHAR)"
    return quoted, uid_l, uid_r


def _total_input_nodes(
    con: DuckCon,
    store: ProjectStore,
    input_tables_map: dict[str, str],
    quoted: str,
    uid_l: str,
    uid_r: str,
    *,
    fast: bool,
) -> int:
    total_nodes = 0
    for in_tbl in input_tables_map.values():
        with contextlib.suppress(Exception):
            total_nodes += count_table_rows(con, in_tbl, store)
    if total_nodes == 0:
        with contextlib.suppress(Exception):
            q = (
                f"SELECT approx_count_distinct(uid) FROM (SELECT unnest([{uid_l}, {uid_r}]) AS uid FROM {quoted}) WHERE uid IS NOT NULL"  # noqa: S608
                if fast
                else f"SELECT COUNT(DISTINCT uid) FROM (SELECT {uid_l} AS uid FROM {quoted} UNION ALL SELECT {uid_r} AS uid FROM {quoted})"  # noqa: S608
            )
            ur = con.execute(q).fetchone()
            total_nodes = int(ur[0]) if ur and ur[0] is not None else 0
    return total_nodes


def _estimate_scored_threshold(
    con: DuckCon,
    store: ProjectStore,
    input_tables_map: dict[str, str],
    scored_tbl: str,
    thresh_val: float,
    cfg: dict[str, Any] | None = None,
) -> tuple[int, int, int]:
    quoted, uid_l, uid_r = _scored_endpoint_sql(con, scored_tbl, cfg if cfg is not None else store.read_config())
    mw_cond = "isfinite(CAST(match_weight AS DOUBLE)) AND CAST(match_weight AS DOUBLE) >= ?"
    pairs_row = con.execute(f"SELECT COUNT(*) FROM {quoted} WHERE {mw_cond}", [thresh_val]).fetchone()  # noqa: S608
    est_pairs = int(pairs_row[0] or 0) if pairs_row else 0
    edge_limit = int(_pkg_attr("_PREFLIGHT_EXACT_EDGE_LIMIT", _PREFLIGHT_EXACT_EDGE_LIMIT))
    fast = est_pairs > edge_limit
    total_nodes = _total_input_nodes(con, store, input_tables_map, quoted, uid_l, uid_r, fast=fast)
    if est_pairs == 0:
        return 0, 0, total_nodes
    if fast:
        row = con.execute(
            f"SELECT approx_count_distinct(u) FROM (SELECT unnest([{uid_l}, {uid_r}]) AS u FROM {quoted} WHERE {mw_cond} AND {uid_l} != {uid_r}) WHERE u IS NOT NULL",  # noqa: S608
            [thresh_val],
        ).fetchone()
        active_cnt = int(row[0] or 0) if row else 0
        if total_nodes > 0:
            active_cnt = min(active_cnt, total_nodes)
        est_clusters = 0 if active_cnt == 0 else max(1, round(active_cnt / 2))
    else:
        stat_row = con.execute(
            f"WITH RECURSIVE raw_edges AS (SELECT {uid_l} AS u, {uid_r} AS v FROM {quoted} WHERE {mw_cond}), "  # noqa: S608
            "dedup_edges AS (SELECT LEAST(u, v) AS u, GREATEST(u, v) AS v FROM raw_edges WHERE u != v GROUP BY 1, 2), "
            "sym_edges AS (SELECT u AS src, v AS dst FROM dedup_edges UNION ALL SELECT v AS src, u AS dst FROM dedup_edges), "
            "comp(n, c) USING KEY (n) AS (SELECT src AS n, MIN(LEAST(src, dst)) AS c FROM sym_edges GROUP BY src UNION "
            "SELECT e.dst AS n, MIN(w.c) AS c FROM comp w JOIN sym_edges e ON w.n = e.src JOIN recurring.comp cur ON e.dst = cur.n WHERE w.c < cur.c GROUP BY e.dst) "
            "SELECT (SELECT COUNT(*) FROM comp), (SELECT COUNT(DISTINCT c) FROM comp)",
            [thresh_val],
        ).fetchone()
        active_cnt, approx_c = (int(stat_row[0] or 0), int(stat_row[1] or 0)) if stat_row else (0, 0)
        est_clusters = 0 if active_cnt == 0 else max(1, approx_c)
    return est_pairs, est_clusters, max(0, (total_nodes or active_cnt) - active_cnt)


def _resolve_preflight_scored_table(
    store: ProjectStore, cfg: dict[str, Any], existing: set[str], req_ver: str | None
) -> str | None:
    if not req_ver:
        return "scored_pairs" if "scored_pairs" in existing else None
    mv_obj = store.get_active_or_latest_model()
    active_ver = (
        mv_obj.version if mv_obj else (str(cfg["active_model_version"]) if cfg.get("active_model_version") else None)
    )
    variants = version_variants(req_ver)
    cands = [f"scored_{v}" for v in variants]
    if active_ver is not None and not set(variants).isdisjoint(version_variants(active_ver)):
        cands.append("scored_pairs")
    return next((c for c in cands if c in existing), None)


def _evaluate_preflight(con: DuckCon, store: ProjectStore, req: PreflightRequest, disk_free: int) -> PreflightResponse:
    cfg = store.read_config()
    if not (input_tables_map := resolve_input_tables(con, cfg)):
        raise prob(
            status.HTTP_409_CONFLICT,
            "NO_INPUT_TABLES",
            "No input tables configured for prediction preflight",
            "Configure at least one input source table before running preflight.",
        )
    rules = [r for r in (cfg.get("blocking") or []) if is_rule_enabled(r) and extract_rule_sql(r).strip()]
    existing = {
        str(r[0])
        for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()
    }
    scored_tbl = _resolve_preflight_scored_table(store, cfg, existing, req.model_version)
    if req.threshold_match_weight is not None and scored_tbl is not None:
        thresh_val = float(req.threshold_match_weight)
        try:
            est_thresh_fn = _pkg_attr("_estimate_scored_threshold", _estimate_scored_threshold)
            est_pairs, est_clusters, est_singletons = est_thresh_fn(
                con, store, input_tables_map, scored_tbl, thresh_val, cfg=cfg
            )
        except duckdb.InterruptException:
            raise
        except Exception as e:
            raise prob(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "THRESHOLD_EVALUATION_FAILED",
                f"Failed evaluating threshold estimate on scored pairs: {e}",
                "Check the scored pairs table structure or configure blocking rules.",
            ) from e
        return PreflightResponse(
            estimated_pairs=est_pairs,
            estimated_disk_bytes=0,
            estimated_duration_s=0.0,
            disk_available_bytes=disk_free,
            is_feasible=True,
            warning=_BULK_SCORE_FLOOR_WARNING if thresh_val < -4.0 else None,
            estimated_clusters=est_clusters,
            estimated_singletons=est_singletons,
            pairs_above_threshold=est_pairs,
        )
    if not rules:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "NO_BLOCKING_RULES",
            "No blocking rules configured for prediction preflight",
            "Configure blocking rules or ensure scored pairs are available.",
        )
    est_fn = _pkg_attr("estimate_predict_resources", estimate_predict_resources)
    est = est_fn(
        con=con,
        input_tables=input_tables_map,
        rules=rules,
        sample_fraction=req.sample_fraction,
        project_dir=store.project_dir if not store.in_memory else None,
        disk_free_bytes=disk_free,
        store=store,
        link_type=resolve_link_type(cfg, len(input_tables_map)),
    )
    return PreflightResponse(
        estimated_pairs=est.estimated_pairs,
        estimated_disk_bytes=est.estimated_disk_bytes,
        estimated_duration_s=est.estimated_duration_s,
        disk_available_bytes=est.disk_available_bytes,
        is_feasible=est.is_feasible,
        warning=est.warning,
    )
