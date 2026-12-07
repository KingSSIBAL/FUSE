"""Bridge-resolution cluster mutations, rollback snapshots, and UID column helpers."""

from __future__ import annotations

import contextlib
import re
import shutil
import uuid
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import (
    _configured_source_canon_map,
    _lower_pfx,
    _normalize_uid_col_sql,
    _should_mount_active_clusters,
    _strip_src_pfx,
)
from fused_engine.cluster.metrics import _is_explicit_single_dedupe
from fused_engine.storage.models import canonical_model_version_id, version_variants

from .storage import _replace_view_atomic, _store_write_locks

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    import duckdb

    from fused_engine.storage.store import ProjectStore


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
