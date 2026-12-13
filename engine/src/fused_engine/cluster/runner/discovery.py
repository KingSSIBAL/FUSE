"""Scored-file discovery, edge caching, all-nodes SQL construction, and output materialization."""

from __future__ import annotations

import contextlib
import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _configured_source_canon_map, _qualify_uid_sql, _strip_src_pfx
from fused_engine.cluster.metrics import (
    _filter_valid_parquet_iter,
    _preferred_pair_uid,
    _resolve_cfg_input_tables,
    _valid_parquet_paths,
)
from fused_engine.cluster.persist import _stage_parquet_path
from fused_engine.storage.models import canonical_model_version_id, resolve_model_version, version_variants

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import duckdb

    from fused_engine.schemas import JobContext


@dataclass
class ClusterSummary:
    output_table: str
    total_clusters: int = 0
    singletons: int = 0
    multi_record_clusters: int = 0
    max_cluster_size: int = 0
    total_records: int = 0
    method: str = "connected_components"
    threshold_preset: str | None = None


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
