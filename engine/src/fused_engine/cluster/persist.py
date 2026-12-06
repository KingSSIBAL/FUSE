"""Cluster persistence, KPI recording, and bridge resolution updates."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import canonical_model_version_id, resolve_model_version, version_variants

from .incremental import (
    _check_con_cancelled,
    _configured_source_canon_map,
    _lower_pfx,
    _normalize_uid_col_sql,
    _qualify_uid_sql,
    _should_mount_active_clusters,
    _strip_src_pfx,
    _table_exists,
)
from .metrics import HAIRBALL_NODE_LIMIT, GraphMetricsSummary, _is_explicit_single_dedupe, summarize_cluster_sizes

if TYPE_CHECKING:
    import duckdb

    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)


def _replace_view_atomic(con: Any, name: str, select_sql: str) -> None:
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


def _store_write_locks(store: Any) -> tuple[Any, Any]:
    return (
        getattr(store, "_sqlite_lock", None) or contextlib.nullcontext(),
        getattr(store, "_lock", None) or contextlib.nullcontext(),
    )


def _stage_parquet_path(con: duckdb.DuckDBPyConnection, store: Any, rel_name: str) -> Path | None:
    if getattr(store, "in_memory", True):
        return None
    temp_dir = Path(getattr(store, "temp_dir", store.project_dir / "temp")).resolve()
    with contextlib.suppress(Exception):
        if (
            (
                row := con.execute(
                    "SELECT sql FROM duckdb_views() WHERE view_name = ? AND schema_name = 'main'",
                    [su.unquote_identifier(rel_name)],
                ).fetchone()
            )
            and row[0]
            and (m := re.search(r"read_parquet\('((?:''|[^'])+)'\)", str(row[0]), re.IGNORECASE))
        ):
            cand = Path(m.group(1).replace("''", "'")).resolve()
            if cand.name.startswith("_fused_clusters_") and cand.parent == temp_dir:
                return cand
    return None


def _cleanup_stale_cluster_variants(
    store: ProjectStore, cur: Any, model_version: str, cache_dir: Path | None, target_pq: Path | None
) -> None:
    target_norm = os.path.normcase(target_pq.resolve()) if target_pq is not None else None
    hydrated = getattr(store, "_hydrated_views", None)
    for variant in version_variants(model_version):
        if variant.lower() != model_version.lower():
            sib_rel = f"clusters_{variant}"
            su.drop_rel(cur, sib_rel)
            if isinstance(hydrated, set):
                hydrated.discard(sib_rel)
        if cache_dir is not None and target_norm is not None:
            sib_pq = cache_dir / f"clusters_{variant}.parquet"
            if os.path.normcase(sib_pq.resolve()) != target_norm:
                with contextlib.suppress(OSError):
                    sib_pq.unlink(missing_ok=True)


def _write_clusters_cache_parquet(
    store: ProjectStore, cur: Any, query_sql: str, model_version: str, target_table: str
) -> None:
    cache_dir = getattr(store, "cache_dir", store.project_dir / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_pq = cache_dir / f"clusters_{model_version}.parquet"
    try:
        store.write_parquet_atomic(query_sql, target_pq, con=cur, mount_view_as=target_table)
    except Exception:
        with contextlib.suppress(Exception):
            store.hydrate_views(con=getattr(cur, "_raw", getattr(cur, "_cursor", cur)))
        raise
    _cleanup_stale_cluster_variants(store, cur, model_version, cache_dir, target_pq)


def _resolve_hairball_cutoff(
    metrics: GraphMetricsSummary | dict[str, Any] | None, hairball_node_cutoff: int | None
) -> int:
    if hairball_node_cutoff is not None:
        return max(1, int(hairball_node_cutoff))
    if isinstance(metrics, Mapping) and metrics.get("hairball_node_cutoff") is not None:
        return max(1, int(metrics["hairball_node_cutoff"]))
    if (gm_cut := getattr(metrics, "hairball_node_cutoff", None)) is not None:
        return max(1, int(gm_cut))
    return HAIRBALL_NODE_LIMIT


def _build_cluster_kpis(sz: dict[str, Any], metrics: GraphMetricsSummary | dict[str, Any] | None) -> dict[str, Any]:
    m_dict = (metrics.to_dict() if hasattr(metrics, "to_dict") else dict(metrics)) if metrics is not None else {}
    kpis: dict[str, Any] = {
        "total_clusters": sz["total_clusters"],
        "singletons": sz["singletons"],
        "multi_record_clusters": sz["multi_record_clusters"],
        "max_cluster_size": sz["max_cluster_size"],
        "size_histogram": sz["size_histogram"],
        "density_summary": m_dict.get("density_summary", {"mean_density": 1.0}),
        "suspicious_clusters": m_dict.get("suspicious_clusters", []),
        "ktruss_hairball_count": int(m_dict.get("ktruss_hairball_count", 0)),
        "min_maxst_confidence": m_dict.get("min_maxst_confidence"),
    }
    if m_dict.get("truth_col"):
        kpis["truth_col"] = m_dict["truth_col"]
    return kpis


def _persist_empty_clusters_table(
    store: ProjectStore, cur: Any, model_version: str, target_table: str
) -> dict[str, Any]:
    q_target = su.escape_identifier(target_table)
    if store.in_memory:
        su.drop_rel(cur, "clusters")
        su.drop_rel(cur, target_table)
        cur.execute(f"CREATE OR REPLACE TABLE {q_target} (cluster_id VARCHAR, unique_id VARCHAR)")
        _cleanup_stale_cluster_variants(store, cur, model_version, None, None)
    else:
        _write_clusters_cache_parquet(
            store,
            cur,
            "SELECT CAST(NULL AS VARCHAR) AS cluster_id, CAST(NULL AS VARCHAR) AS unique_id WHERE FALSE",
            model_version,
            target_table,
        )
    if target_table != "clusters":
        _replace_view_atomic(cur, "clusters", f"SELECT cluster_id, unique_id FROM {q_target}")  # noqa: S608
    return {
        "total_clusters": 0,
        "singletons": 0,
        "multi_record_clusters": 0,
        "max_cluster_size": 0,
        "size_histogram": {},
        "density_summary": {"mean_density": 1.0, "min_density": 1.0, "max_density": 1.0},
        "suspicious_clusters": [],
    }


def _verify_no_cluster_row_drops(cur: Any, clusters_table: str) -> tuple[int, str]:
    q_src = su.escape_identifier(clusters_table)
    src_cols = {c.lower(): c for c in su.describe_cols(cur, clusters_table)}
    uid_col = src_cols.get("unique_id") or src_cols.get("id") or "unique_id"
    q_uid = su.escape_identifier(uid_col)
    if "source_dataset" in src_cols:
        q_sd = su.escape_identifier(src_cols["source_dataset"])
        key_expr = _qualify_uid_sql(q_uid, q_sd, lower_pfx=True)
        sel_cols = f"cluster_id, {_qualify_uid_sql(q_uid, q_sd)} AS unique_id"
        part_expr = key_expr
    else:
        key_expr = f"CAST({q_uid} AS VARCHAR)"
        sel_cols = f"cluster_id, {q_uid} AS unique_id" if uid_col != "unique_id" else "cluster_id, unique_id"
        part_expr = q_uid
    row = cur.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT CASE WHEN {q_uid} IS NOT NULL THEN {key_expr} END) FROM {q_src}"  # noqa: S608
    ).fetchone()
    tot_in, dist_in = (int(row[0] or 0), int(row[1] or 0)) if row else (0, 0)
    if dist_in != tot_in:
        raise ValueError(
            f"Refusing to persist clusters from '{clusters_table}': {tot_in - dist_in} duplicate or NULL unique_id row(s) would be dropped."
        )
    return (
        tot_in,
        f"SELECT {sel_cols} FROM {q_src} QUALIFY ROW_NUMBER() OVER (PARTITION BY {part_expr} ORDER BY cluster_id) = 1",  # noqa: S608
    )


def _persist_inmem_populated_clusters(
    store: ProjectStore, cur: Any, model_version: str, target_table: str, dedup_sql: str, expected_rows: int
) -> dict[str, Any]:
    q_target = su.escape_identifier(target_table)
    stg_table = f"{target_table}__staging"
    q_stg = su.escape_identifier(stg_table)
    cur.execute(f"CREATE OR REPLACE TABLE {q_stg} AS {dedup_sql}")
    try:
        sz = summarize_cluster_sizes(cur, stg_table)
        if int(sz["total_records"]) != expected_rows:
            raise ValueError(
                f"Cluster persistence row mismatch for '{target_table}': expected {expected_rows}, got {sz['total_records']}."
            )
        if target_table != "clusters":
            su.drop_rel(cur, "clusters")
        su.drop_rel(cur, target_table)
        cur.execute(f"ALTER TABLE {q_stg} RENAME TO {q_target}")
        _cleanup_stale_cluster_variants(store, cur, model_version, None, None)
        if target_table != "clusters":
            cur.execute(f'CREATE OR REPLACE VIEW "clusters" AS SELECT cluster_id, unique_id FROM {q_target}')  # noqa: S608
    finally:
        su.drop_rel(cur, stg_table)
    return sz


def _persist_populated_clusters_table(
    store: ProjectStore,
    cur: Any,
    model_version: str,
    target_table: str,
    clusters_table: str,
    metrics: GraphMetricsSummary | dict[str, Any] | None,
) -> dict[str, Any]:
    q_target = su.escape_identifier(target_table)
    tot_in, dedup_sql = _verify_no_cluster_row_drops(cur, clusters_table)
    if store.in_memory:
        return _build_cluster_kpis(
            _persist_inmem_populated_clusters(store, cur, model_version, target_table, dedup_sql, tot_in), metrics
        )
    stage_pq = _stage_parquet_path(cur, store, clusters_table) if clusters_table != target_table else None
    _write_clusters_cache_parquet(store, cur, dedup_sql, model_version, target_table)
    if target_table != "clusters":
        _replace_view_atomic(cur, "clusters", f"SELECT cluster_id, unique_id FROM {q_target}")  # noqa: S608
    if stage_pq is not None:
        with contextlib.suppress(OSError):
            stage_pq.unlink(missing_ok=True)
    sz = summarize_cluster_sizes(cur, target_table)
    if int(sz["total_records"]) != tot_in:
        raise ValueError(
            f"Cluster persistence row mismatch for '{target_table}': expected {tot_in}, got {sz['total_records']}."
        )
    return _build_cluster_kpis(sz, metrics)


def persist_clusters(
    store: ProjectStore,
    model_version: str,
    clusters_table: str = "clusters",
    metrics: GraphMetricsSummary | dict[str, Any] | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
    threshold_weight: float | None = None,
    hairball_node_cutoff: int | None = None,
    method: str | None = None,
) -> None:
    model_version = canonical_model_version_id(model_version)
    eff_cutoff = _resolve_hairball_cutoff(metrics, hairball_node_cutoff)
    sqlite_lock, lock_ctx = _store_write_locks(store)
    with sqlite_lock, lock_ctx:
        should_close, cur = con is None, (store.get_duckdb_cursor() if con is None else con)
        try:
            target_table = f"clusters_{model_version}"
            kpis = (
                _persist_empty_clusters_table(store, cur, model_version, target_table)
                if not _table_exists(cur, clusters_table)
                else _persist_populated_clusters_table(store, cur, model_version, target_table, clusters_table, metrics)
            )
            if method:
                kpis["method"] = method
            _check_con_cancelled(cur)

            @retriable_uow()
            def _save_model_metrics() -> None:
                with store.uow() as session:
                    if (mv := resolve_model_version(session, model_version)) is not None:
                        mv.metrics_json = {
                            **(mv.metrics_json or {}),
                            "cluster_metrics": kpis,
                            "hairball_node_cutoff": eff_cutoff,
                        }
                        if threshold_weight is not None:
                            mv.threshold_weight = float(threshold_weight)
                        session.add(mv)

            _save_model_metrics()
        finally:
            if should_close:
                cur.close()


def _resolve_clusters_view_version(con: duckdb.DuckDBPyConnection, tbl: str) -> str | None:
    if tbl.startswith("clusters_"):
        return tbl.removeprefix("clusters_")
    with contextlib.suppress(Exception):
        if (
            row := con.execute(
                "SELECT sql FROM duckdb_views() WHERE view_name = ? AND schema_name = 'main'", [tbl]
            ).fetchone()
        ) and row[0]:
            v_sql = str(row[0])
            if m := (
                re.search(r"clusters_(v[A-Za-z0-9_-]+)\.parquet\b", v_sql, re.IGNORECASE)
                or re.search(r'\bFROM\s+(?:"?main"?\.)?"?clusters_(v[A-Za-z0-9_-]+)"?', v_sql, re.IGNORECASE)
            ):
                return m.group(1)
        if (
            rev := con.execute(
                "SELECT view_name FROM duckdb_views() WHERE schema_name = 'main' AND view_name LIKE 'clusters_v%' AND regexp_matches(sql, '\\bFROM\\s+\"?clusters\"?\\b', 'i') LIMIT 1"
            ).fetchone()
        ) and rev[0]:
            return str(rev[0]).removeprefix("clusters_")
    return None


def _resolve_target_bridge_clusters_table(con: duckdb.DuckDBPyConnection, model_version: str | None) -> str | None:
    if model_version:
        for ver in version_variants(model_version):
            cand = f"clusters_{ver}"
            if su.SAFE_IDENTIFIER_REGEX.match(cand) and su.table_exists(con, cand):
                return cand
    return su.resolve_active_clusters_table(con)


def _cleanup_bridge_backup(store: ProjectStore, bak_pq: Path | None, bak_tbl: str) -> None:
    if bak_pq is not None:
        with contextlib.suppress(OSError):
            bak_pq.unlink(missing_ok=True)
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as dcon:
        su.drop_rel(dcon, bak_tbl)


def resolve_clusters_uid_col(con: Any, tbl: str, cfg: Mapping[str, Any] | None = None) -> str:
    cols = su.describe_cols(con, tbl)
    non_meta = [c for c in cols if c.lower() not in ("cluster_id", "source_dataset")]
    cm = {c.lower(): c for c in non_meta}
    if cfg and (hit := su.resolve_unique_id_col(con, tbl, cfg=dict(cfg))) in non_meta:
        return hit
    return cm.get("unique_id") or cm.get("id") or (non_meta[0] if non_meta else "unique_id")


_resolve_clusters_uid_col = resolve_clusters_uid_col


def _restore_inmem_bridge_backup(
    rcon: duckdb.DuckDBPyConnection, bak_tbl: str, mount_name: str, existing_rels: list[str]
) -> None:
    su.drop_rel(rcon, mount_name)
    rcon.execute(f"ALTER TABLE {su.escape_identifier(bak_tbl)} RENAME TO {su.escape_identifier(mount_name)}")
    for r_name in existing_rels:
        if r_name != mount_name:
            _replace_view_atomic(rcon, r_name, su.project_select_sql(rcon, mount_name))


def _rollback_bridge_clusters(
    store: ProjectStore,
    tbl: str,
    target_pq: Path,
    bak_pq: Path | None,
    bak_tbl: str,
    existing_rels: list[str],
    *,
    in_mem: bool,
    had_pq: bool,
    update_active: bool,
) -> None:
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as rcon:
        if bak_pq is not None and bak_pq.is_file():
            su.replace_atomic(bak_pq, target_pq)
            store.hydrate_views(con=rcon)
            return
        if not in_mem and not had_pq:
            with contextlib.suppress(OSError):
                target_pq.unlink(missing_ok=True)
        if su.table_exists(rcon, bak_tbl):
            _restore_inmem_bridge_backup(rcon, bak_tbl, "clusters" if update_active else tbl, existing_rels)
        elif not in_mem and not had_pq:
            for r_name in {tbl, "clusters", *existing_rels} if update_active else {tbl, *existing_rels}:
                su.drop_rel(rcon, r_name)
            store.hydrate_views(con=rcon)


def _snapshot_bridge_clusters_state(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    tbl: str,
    target_pq: Path,
    existing_rels: list[str],
    *,
    update_active: bool,
) -> Callable[[bool], None]:
    in_mem = getattr(store, "in_memory", False)
    bak_pq: Path | None = None
    bak_tbl = f"_fused_br_bak_{uuid.uuid4().hex[:8]}"
    had_pq = not in_mem and target_pq.is_file()
    if had_pq:
        bak_pq = target_pq.with_name(f".{target_pq.name}.{uuid.uuid4().hex[:8]}.bak")
        shutil.copyfile(target_pq, bak_pq)
    else:
        con.execute(f"CREATE TABLE {su.escape_identifier(bak_tbl)} AS {su.project_select_sql(con, tbl)}")
    return lambda ok: (
        _cleanup_bridge_backup(store, bak_pq, bak_tbl)
        if ok
        else _rollback_bridge_clusters(
            store,
            tbl,
            target_pq,
            bak_pq,
            bak_tbl,
            existing_rels,
            in_mem=in_mem,
            had_pq=had_pq,
            update_active=update_active,
        )
    )


def _normalize_bridge_src_and_uid(br_uid: str, br_src: str | None, src_map: Mapping[str, str]) -> tuple[str, str, str]:
    raw_s = _strip_src_pfx(br_src.strip()) if br_src and br_src.strip() else ""
    canon_s = src_map.get(raw_s.lower(), raw_s) if raw_s else ""
    clean_low = canon_s.lower() if canon_s and canon_s.lower() != "default" else ""
    bare_uid = (
        br_uid.split(":", 1)[1]
        if clean_low and ":" in br_uid and _strip_src_pfx(br_uid.split(":", 1)[0].strip()).lower() == clean_low
        else br_uid
    )
    return canon_s, clean_low, bare_uid


def _is_multisource_bridge_table(
    con: duckdb.DuckDBPyConnection,
    q_tbl: str,
    q_uid: str,
    clean_low: str,
    bare_uid: str,
    cfg: Mapping[str, Any] | None,
    src_map: Mapping[str, str] | None = None,
) -> bool:
    if not clean_low:
        return False
    srcs = (cfg or {}).get("sources") or ()
    if len(srcs) >= 2 and su.resolve_link_type(dict(cfg or {}), len(srcs)) != "dedupe_only":
        return True
    if _is_explicit_single_dedupe(cfg):
        return False
    norm_col = _normalize_uid_col_sql(q_uid, src_map, lower_pfx=True, is_ms=True)
    return (
        con.execute(f"SELECT 1 FROM {q_tbl} WHERE {norm_col} = ? LIMIT 1", [f"{clean_low}:{bare_uid}"]).fetchone()  # noqa: S608
        is not None
    )


def _sql_in_list(vals: Sequence[str]) -> str:
    return ", ".join(su.sql_str(v) for v in vals)


def _build_bridge_uid_predicate(
    con: duckdb.DuckDBPyConnection,
    q_tbl: str,
    q_uid: str,
    q_src: str | None,
    br_uid: str,
    br_src: str | None,
    cfg: Mapping[str, Any] | None,
) -> tuple[str, str, str | None, str]:
    src_map = _configured_source_canon_map(cfg)
    canon_s, clean_low, bare_uid = _normalize_bridge_src_and_uid(br_uid, br_src, src_map)
    norm_ms_uid = _normalize_uid_col_sql(q_uid, src_map, lower_pfx=True, is_ms=True)
    if q_src is not None and clean_low:
        row_src_low = su.canon_src_sql(q_src, src_map, default_empty=None)
        uid_cands = list(dict.fromkeys([br_uid, bare_uid, f"{canon_s}:{bare_uid}", f"{clean_low}:{bare_uid}"]))
        target_qual = su.sql_str(f"{clean_low}:{bare_uid}")
        pred = (
            f"(((CAST({q_uid} AS VARCHAR) IN ({_sql_in_list(uid_cands)}) OR {norm_ms_uid} = {target_qual}) AND {row_src_low} = {su.sql_str(clean_low)}) "
            f"OR (({q_src} IS NULL OR TRIM(CAST({q_src} AS VARCHAR)) = '') AND {norm_ms_uid} = {target_qual}))"
        )
        return pred, bare_uid, canon_s, f"{canon_s}:{bare_uid}"
    if _is_multisource_bridge_table(con, q_tbl, q_uid, clean_low, bare_uid, cfg, src_map):
        pref_cands = list(
            dict.fromkeys([f"{clean_low}:{bare_uid}", _lower_pfx(br_uid, is_ms=True, source_canon_map=src_map)])
        )
        qual_ins = f"{canon_s}:{bare_uid}"
        return f"{norm_ms_uid} IN ({_sql_in_list(pref_cands)})", qual_ins, None, qual_ins
    return (
        f"CAST({q_uid} AS VARCHAR) = {su.sql_str(br_uid)}",
        br_uid,
        (canon_s or None if q_src is not None else None),
        br_uid,
    )


def _bridge_row_predicate(uid_pred: str, pseudo_cid: str, cand_cids: list[str], action: str) -> str:
    if action == "merge" and cand_cids:
        return f"({uid_pred} OR CAST(cluster_id AS VARCHAR) = {su.sql_str(pseudo_cid)} OR CAST(cluster_id AS VARCHAR) IN ({_sql_in_list(cand_cids)}))"
    if action in ("attach", "merge"):
        return f"({uid_pred} OR CAST(cluster_id AS VARCHAR) = {su.sql_str(pseudo_cid)})"
    return uid_pred


def _bridge_uid_fits_type(con: duckdb.DuckDBPyConnection, ins_uid: str, uid_type: str) -> bool:
    u = uid_type.strip().upper()
    if any(tok in u for tok in ("CHAR", "TEXT", "STRING")):
        return True
    row = con.execute(f"SELECT CAST(TRY_CAST(? AS {uid_type}) AS VARCHAR) = ?", [ins_uid, ins_uid]).fetchone()
    return bool(row and row[0])


def _build_bridge_resolution_sql(
    con: duckdb.DuckDBPyConnection,
    tbl: str,
    br_uid: str,
    br_src: str | None,
    cand_cids: list[str],
    action: str,
    target_cid: str,
    cfg: Mapping[str, Any] | None,
) -> str:
    q_tbl = su.escape_identifier(tbl)
    desc = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {q_tbl}").fetchall()]
    lmap = {c.lower(): (c, t) for c, t in desc}
    uid_col = resolve_clusters_uid_col(con, tbl, cfg)
    uid_type = lmap.get(uid_col.lower(), (uid_col, "VARCHAR"))[1]
    src_col = lmap["source_dataset"][0] if "source_dataset" in lmap else None
    q_uid = su.escape_identifier(uid_col)
    q_src = su.escape_identifier(src_col) if src_col else None
    uid_pred, ins_uid, ins_src, pseudo_cid = _build_bridge_uid_predicate(con, q_tbl, q_uid, q_src, br_uid, br_src, cfg)
    actual_row = con.execute(f"SELECT CAST(cluster_id AS VARCHAR) FROM {q_tbl} WHERE {uid_pred} LIMIT 1").fetchone()  # noqa: S608
    eff_bridge_cid = str(actual_row[0]) if (actual_row and actual_row[0] is not None) else pseudo_cid
    row_pred = _bridge_row_predicate(uid_pred, eff_bridge_cid, cand_cids, action)
    widen_uid = not _bridge_uid_fits_type(con, ins_uid, uid_type)
    eff_uid_type = "VARCHAR" if widen_uid else uid_type
    other_cols = [
        (
            f"CAST({su.escape_identifier(c)} AS VARCHAR) AS {su.escape_identifier(c)}"
            if widen_uid and c.lower() == uid_col.lower()
            else su.escape_identifier(c)
        )
        for c, _ in desc
        if c.lower() != "cluster_id"
    ]
    other_sel = f", {', '.join(other_cols)}" if other_cols else ""
    ins_cols = [
        f"CAST({su.sql_str(target_cid)} AS VARCHAR) AS cluster_id",
        f"CAST({su.sql_str(ins_uid)} AS {eff_uid_type}) AS {q_uid}",
    ]
    if q_src is not None:
        src_lit = "NULL" if ins_src is None else su.sql_str(ins_src)
        ins_cols.append(f"CAST({src_lit} AS VARCHAR) AS {q_src}")
    return (
        f"SELECT CASE WHEN {row_pred} THEN CAST({su.sql_str(target_cid)} AS VARCHAR) ELSE CAST(cluster_id AS VARCHAR) END AS cluster_id{other_sel} FROM {q_tbl} "  # noqa: S608
        f"UNION ALL BY NAME SELECT {', '.join(ins_cols)} WHERE NOT EXISTS (SELECT 1 FROM {q_tbl} WHERE {uid_pred})"
    )


def _resolve_bridge_target_parquet(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    tbl: str,
    model_version: str | None,
    cfg: Mapping[str, Any] | None,
) -> tuple[Path, list[str]]:
    cache_dir = getattr(store, "cache_dir", store.project_dir / "cache")
    raw_ver = _resolve_clusters_view_version(con, tbl) or str((cfg or {}).get("active_model_version") or "v1")
    ver = canonical_model_version_id(model_version) if model_version else canonical_model_version_id(raw_ver)
    v_rels = [f"clusters_{v}" for v in version_variants(ver)]
    existing_rels = [r for r in dict.fromkeys([tbl, *v_rels]) if r != "clusters" and su.table_exists(con, r)]
    if tbl.startswith("clusters_"):
        return cache_dir / f"{tbl}.parquet", existing_rels
    existing_pq = (
        None
        if getattr(store, "in_memory", False)
        else next((p for r in v_rels if (p := cache_dir / f"{r}.parquet").is_file()), None)
    )
    stem = existing_rels[0] if existing_rels else f"clusters_{ver}"
    return existing_pq or (cache_dir / f"{stem}.parquet"), existing_rels


def _remount_sibling_cluster_views(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    target_pq: Path,
    mount_target: str,
    existing_rels: Sequence[str],
) -> None:
    has_disk_pq = not getattr(store, "in_memory", False) and target_pq.is_file()
    for rel_name in existing_rels:
        if rel_name != mount_target:
            view_sel = (
                f"SELECT * FROM read_parquet({su.sql_str(target_pq.resolve())})"  # noqa: S608
                if has_disk_pq
                else su.project_select_sql(con, mount_target)
            )
            _replace_view_atomic(con, rel_name, view_sel)


def apply_bridge_resolution_to_clusters(
    store: ProjectStore,
    br_uid: str,
    cand_cids: list[str],
    action: str,
    target_cid: str,
    *,
    br_src: str | None = None,
    model_version: str | None = None,
) -> Callable[[bool], None]:
    sqlite_lock, lock_ctx = _store_write_locks(store)
    with sqlite_lock, lock_ctx:
        con = store.get_duckdb_cursor()
        try:
            if (tbl := _resolve_target_bridge_clusters_table(con, model_version)) is None:
                return lambda _ok: None
            cfg = store.read_config() if hasattr(store, "read_config") else None
            update_active = _should_mount_active_clusters(store, tbl, model_version)
            bridge_sql = _build_bridge_resolution_sql(con, tbl, br_uid, br_src, cand_cids, action, target_cid, cfg)
            target_pq, existing_rels = _resolve_bridge_target_parquet(con, store, tbl, model_version, cfg)
            finalize = _snapshot_bridge_clusters_state(
                con, store, tbl, target_pq, existing_rels, update_active=update_active
            )
            try:
                mount_target = "clusters" if update_active else tbl
                store.write_parquet_atomic(bridge_sql, target_pq, con=con, mount_view_as=mount_target)
                _remount_sibling_cluster_views(con, store, target_pq, mount_target, existing_rels)
            except Exception:
                with contextlib.suppress(Exception):
                    con.close()
                finalize(False)
                raise
            return finalize
        finally:
            with contextlib.suppress(Exception):
                con.close()
