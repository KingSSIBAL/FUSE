"""Touched-subgraph incremental record matching and bridge resolution (P-14)."""

from __future__ import annotations

import contextlib
import logging
import math
import random
import re
import shutil
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
import splink.blocking_rule_library as brl
import splink.comparison_library as cl
from sqlalchemy import delete, select

from fused_engine import sqlutil as su
from fused_engine.schemas import MacroDefinition
from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.cluster import cluster_active_nodes_standalone, cluster_single_best_links_standalone
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import drop_temp_views, union_proj_exprs, widened_union_cols
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import BridgeResolution, Job, ModelVersion, canonical_model_version_id
from fused_engine.storage.store import _scored_bases, _ver_key

if TYPE_CHECKING:
    import duckdb

    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)
_META_RECORD_COLS: frozenset[str] = frozenset({"unique_id", "id", "__row", "source_dataset", "candidate_links", "cluster", "cluster_id", "__fuse_truth_cluster", "ground_truth", "rec_id", "__raw_rec_id"})


def _strip_src_pfx(name: str) -> str:
    return re.sub(r"^src_", "", re.sub(r"^norm_", "", su.unquote_identifier(name), flags=re.IGNORECASE), flags=re.IGNORECASE)


def _lower_pfx(uid: str, *, is_ms: bool = True, source_canon_map: Mapping[str, str] | None = None) -> str:
    if ":" not in uid:
        return uid
    pfx, rest = uid.split(":", 1)
    stripped = _strip_src_pfx(pfx.strip())
    has_tbl_pfx = stripped.lower() != pfx.strip().lower()
    canon_val = next((v for k, v in source_canon_map.items() if k.lower() == stripped.lower()), None) if source_canon_map else None
    in_map = canon_val is not None or (any(v.lower() == stripped.lower() for v in source_canon_map.values()) if source_canon_map else False)
    if not is_ms and not (has_tbl_pfx or in_map):
        return uid
    return f"{(canon_val or stripped).lower()}:{rest}"


def _canon_src_sql(expr: str, source_canon_map: Mapping[str, str] | None = None) -> str:
    base = f"regexp_replace(TRIM(CAST({expr} AS VARCHAR)), '^(?:norm_)?(?:src_)?', '', 'i')"
    if not source_canon_map:
        return base
    cases = " ".join(f"WHEN LOWER({base}) = {su.sql_str(k.lower())} THEN {su.sql_str(v)}" for k, v in source_canon_map.items())
    return f"CASE {cases} ELSE {base} END"


def _normalize_uid_col_sql(col_expr: str, source_canon_map: Mapping[str, str] | None = None, *, lower_pfx: bool = False, is_ms: bool = False) -> str:
    u_str = f"CAST({col_expr} AS VARCHAR)"
    pfx, rest = f"split_part({u_str}, ':', 1)", f"substr({u_str}, strpos({u_str}, ':') + 1)"
    c_pfx = _canon_src_sql(pfx, source_canon_map)
    out_pfx = f"LOWER({c_pfx})" if lower_pfx else c_pfx
    if lower_pfx and is_ms:
        return f"CASE WHEN strpos({u_str}, ':') > 0 THEN ({out_pfx} || ':' || {rest}) ELSE {u_str} END"
    has_tbl_pfx = f"regexp_matches(LOWER(TRIM({pfx})), '^(?:norm_|src_)')"
    if source_canon_map:
        keys = sorted({k.lower() for k in source_canon_map} | {v.lower() for v in source_canon_map.values()})
        in_map = f"LOWER({c_pfx}) IN ({', '.join(su.sql_str(k) for k in keys)})"
    else:
        in_map = "FALSE"
    return f"CASE WHEN strpos({u_str}, ':') > 0 AND ({has_tbl_pfx} OR {in_map}) THEN ({out_pfx} || ':' || {rest}) ELSE {u_str} END"


def _qualify_uid_sql(col_expr: str, src_expr: str, source_canon_map: Mapping[str, str] | None = None, *, lower_pfx: bool = False, is_ms: bool = True, strip_same_src_pfx: bool = True) -> str:
    u_str = f"CAST({col_expr} AS VARCHAR)"
    c_src = _canon_src_sql(src_expr, source_canon_map)
    out_src = f"LOWER({c_src})" if lower_pfx else c_src
    null_case = _normalize_uid_col_sql(col_expr, source_canon_map, lower_pfx=lower_pfx, is_ms=is_ms)
    if not strip_same_src_pfx:
        return f"CASE WHEN {src_expr} IS NULL OR TRIM(CAST({src_expr} AS VARCHAR)) = '' THEN {null_case} ELSE ({out_src} || ':' || {u_str}) END"
    pfx = f"split_part({u_str}, ':', 1)"
    rest = f"substr({u_str}, strpos({u_str}, ':') + 1)"
    c_pfx = _canon_src_sql(pfx, source_canon_map)
    return f"CASE WHEN {src_expr} IS NULL OR TRIM(CAST({src_expr} AS VARCHAR)) = '' THEN {null_case} WHEN strpos({u_str}, ':') > 0 AND LOWER({c_pfx}) = LOWER({c_src}) THEN ({out_src} || ':' || {rest}) ELSE ({out_src} || ':' || {u_str}) END"


def _configured_uid_cols(cfg: Mapping[str, Any] | None) -> tuple[str, ...]:
    if not isinstance(cfg, Mapping):
        return ()
    cols: list[str] = []
    if isinstance(top := cfg.get("unique_id_column_name"), str) and top.strip():
        cols.append(top.strip())
    for s in cfg.get("sources") or ():
        if isinstance(s, Mapping) and isinstance(u := s.get("unique_id_col"), str) and u.strip():
            cols.append(u.strip())
    return tuple(dict.fromkeys(cols))


def _configured_source_uid_map(cfg: Mapping[str, Any] | None) -> dict[str, str]:
    if not isinstance(cfg, Mapping):
        return {}
    out: dict[str, str] = {}
    for s in cfg.get("sources") or ():
        if isinstance(s, Mapping) and isinstance(u := s.get("unique_id_col"), str) and (us := u.strip()):
            for k in ("name", "alias", "table"):
                if isinstance(sn := s.get(k), str) and sn.strip():
                    out[_strip_src_pfx(sn.strip()).lower()] = us
    return out


def _configured_source_canon_map(cfg: Mapping[str, Any] | None) -> dict[str, str]:
    if not isinstance(cfg, Mapping):
        return {}
    out: dict[str, str] = {}
    for s in cfg.get("sources") or ():
        if isinstance(s, Mapping):
            names = [_strip_src_pfx(sn.strip()) for k in ("name", "alias", "table") if isinstance(sn := s.get(k), str) and sn.strip()]
            if names:
                for n in names:
                    out.setdefault(n.lower(), names[0])
    return out


def _ci_get(d: Mapping[str, Any], *keys: str) -> Any:
    for k in keys:
        if (v := d.get(k)) is not None and (not isinstance(v, str) or v.strip() != ""):
            return v
    lmap = {str(dk).lower(): dv for dk, dv in d.items()}
    for k in keys:
        if (v := lmap.get(k.lower())) is not None and (not isinstance(v, str) or v.strip() != ""):
            return v
    return None


def _record_uid_order(rec: Mapping[str, Any], uid_cols: Sequence[str] | str | None = None, source_uid_map: Mapping[str, str] | None = None, source_canon_map: Mapping[str, str] | None = None) -> tuple[tuple[str, ...], str | None]:
    extra = (uid_cols,) if isinstance(uid_cols, str) else tuple(uid_cols or ())
    src_raw = _ci_get(rec, "source_dataset")
    src_stripped = _strip_src_pfx(str(src_raw).strip()) if src_raw is not None and str(src_raw).strip() else ""
    src_canon = (source_canon_map.get(src_stripped.lower()) if source_canon_map else None) or src_stripped
    src_uid = None
    if source_uid_map and src_canon:
        for cand in (src_canon.lower(), src_stripped.lower()):
            if (hit := source_uid_map.get(cand) or next((v for k, v in source_uid_map.items() if str(k).lower() == cand), None)) is not None:
                src_uid = hit
                break
    all_src_pks = {v.lower() for v in source_uid_map.values()} if source_uid_map else set()
    foreign_pks = (all_src_pks - {src_uid.lower()}) if src_uid else (all_src_pks if src_canon else set())
    non_foreign = tuple(k for k in extra if k.lower() not in foreign_pks and (not src_uid or k.lower() != src_uid.lower()))
    foreign = tuple(k for k in extra if k.lower() in foreign_pks)
    if src_uid:
        keys: tuple[str, ...] = (src_uid, "unique_id", *non_foreign, "id", *foreign)
    elif src_canon and foreign_pks:
        keys = (*non_foreign, "unique_id", "id", *foreign)
    elif all_src_pks:
        keys = ("unique_id", *extra, "id")
    else:
        keys = (*extra, "unique_id", "id")
    return tuple(dict.fromkeys(k for k in keys if k)), src_uid


def _extract_uid(rec: dict[str, Any], uid_cols: Sequence[str] | str | None = None, *, source_uid_map: Mapping[str, str] | None = None, source_canon_map: Mapping[str, str] | None = None) -> str | None:
    cand_keys, _ = _record_uid_order(rec, uid_cols, source_uid_map, source_canon_map)
    lmap: dict[str, Any] | None = None
    for k in cand_keys:
        if not k:
            continue
        if (v := rec.get(k)) is not None:
            return str(v)
        if lmap is None:
            lmap = {str(rk).lower(): rv for rk, rv in rec.items()}
        if (v := lmap.get(k.lower())) is not None:
            return str(v)
    return None


def _register_arrow_temp_table(con: duckdb.DuckDBPyConnection, table_name: str, data: dict[str, list[Any]], schema: pa.Schema) -> None:
    v_name = f"{table_name}_arrow_{uuid.uuid4().hex[:8]}"
    con.register(v_name, pa.Table.from_pydict(data, schema=schema))
    try:
        cols = ", ".join(su.escape_identifier(f.name) for f in schema)
        con.execute(f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(table_name)} AS SELECT {cols} FROM {su.escape_identifier(v_name)}")
    finally:
        with contextlib.suppress(Exception):
            con.unregister(v_name)


def _check_con_cancelled(con: duckdb.DuckDBPyConnection) -> None:
    if (ctx := getattr(con, "_ctx", None)) is not None and callable(chk := getattr(ctx, "check_cancelled", None)):
        chk()


def _table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    _check_con_cancelled(con)
    return su.table_exists(con, name)


def _clusters_uid_sql(cl_cols: set[str], alias: str = "", *, is_ms: bool = False, source_canon_map: Mapping[str, str] | None = None, lower_pfx: bool = False, uid_col: str = "unique_id") -> str:
    pfx = f"{alias}." if alias else ""
    q_uid = f"{pfx}{su.escape_identifier(uid_col)}"
    if "source_dataset" in cl_cols:
        return _qualify_uid_sql(q_uid, f"{pfx}source_dataset", source_canon_map, lower_pfx=lower_pfx, is_ms=True)
    if is_ms or source_canon_map:
        return _normalize_uid_col_sql(q_uid, source_canon_map, lower_pfx=lower_pfx, is_ms=is_ms)
    return f"CAST({q_uid} AS VARCHAR)"


def _qualify_uid(raw_uid: str, source_dataset: Any, is_ms: bool, source_canon_map: Mapping[str, str] | None = None) -> str:
    if not is_ms:
        return raw_uid
    if source_dataset is not None and (s := str(source_dataset).strip()) != "":
        raw_canon = _strip_src_pfx(s)
        canon = source_canon_map.get(raw_canon.lower(), raw_canon) if source_canon_map else raw_canon
        if ":" in raw_uid:
            src_part, rest = raw_uid.split(":", 1)
            sp_canon = _strip_src_pfx(src_part)
            sp_mapped = source_canon_map.get(sp_canon.lower(), sp_canon) if source_canon_map else sp_canon
            if sp_mapped.lower() in {canon.lower(), raw_canon.lower()}:
                return f"{canon}:{rest}"
        return f"{canon}:{raw_uid}"
    if ":" in raw_uid:
        src_part, rest = raw_uid.split(":", 1)
        sp_stripped = _strip_src_pfx(src_part)
        has_tbl_pfx = sp_stripped != su.unquote_identifier(src_part)
        if has_tbl_pfx or (source_canon_map and sp_stripped.lower() in source_canon_map):
            canon = source_canon_map.get(sp_stripped.lower(), sp_stripped) if source_canon_map else sp_stripped
            return f"{canon}:{rest}"
    return raw_uid


def _has_multisource_edges(con: duckdb.DuckDBPyConnection, store: ProjectStore | None, cfg: Mapping[str, Any], existing_edges_table: str, *, explicit_single_dedupe: bool) -> bool:
    if not _table_exists(con, existing_edges_table):
        return False
    edge_cols = {c.lower() for c in su.describe_cols(con, existing_edges_table)}
    if not ({"source_dataset_l", "source_dataset_r"} <= edge_cols):
        return False
    q_ed = su.escape_identifier(existing_edges_table)
    src_canon_map = _effective_source_canon_map(con, store, cfg)
    cl_expr = _canon_src_sql("source_dataset_l", src_canon_map)
    cr_expr = _canon_src_sql("source_dataset_r", src_canon_map)
    if con.execute(f"SELECT 1 FROM {q_ed} WHERE LOWER({cl_expr}) != LOWER({cr_expr}) LIMIT 1").fetchone() is not None:
        return True
    if explicit_single_dedupe:
        return False
    return con.execute(f"SELECT 1 FROM {q_ed} WHERE LOWER({cl_expr}) != (SELECT LOWER({cl_expr}) FROM {q_ed} LIMIT 1) LIMIT 1").fetchone() is not None


def _read_store_cfg(store: ProjectStore | None) -> dict[str, Any]:
    if store is not None and hasattr(store, "read_config"):
        return dict(store.read_config() or {})
    return {}


def _detect_multisource(con: duckdb.DuckDBPyConnection, store: ProjectStore | None, clusters_table: str, existing_edges_table: str) -> bool:
    cfg = _read_store_cfg(store)
    sources = cfg.get("sources") or []
    eff_lt = su.resolve_link_type(cfg, len(sources)) if (cfg and sources) else None
    explicit_single_dedupe = eff_lt == "dedupe_only"
    if _table_exists(con, clusters_table):
        cl_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
        if "source_dataset" in cl_cols:
            return True
        if not explicit_single_dedupe and con.execute(f"SELECT 1 FROM {su.escape_identifier(clusters_table)} WHERE strpos(CAST(unique_id AS VARCHAR), ':') > 0 LIMIT 1").fetchone() is not None:
            return True
    if eff_lt is not None and eff_lt != "dedupe_only" and len(sources) > 1:
        return True
    return _has_multisource_edges(con, store, cfg, existing_edges_table, explicit_single_dedupe=explicit_single_dedupe)


def _uid_cmp_key(uid: str, *, is_ms: bool, src_canon_map: Mapping[str, str] | None) -> str:
    return _lower_pfx(uid, is_ms=is_ms, source_canon_map=src_canon_map) if (is_ms or src_canon_map) else uid


def _rebuild_rescored_cluster_edges(
    con: duckdb.DuckDBPyConnection,
    rescored_by_cid: Mapping[str, list[str]],
    node_to_cid: Mapping[str, str],
    rescored_cmp_uids: AbstractSet[str],
    existing_edges_table: str,
    eff_uid_cols: Sequence[str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    threshold_weight: float,
) -> list[tuple[str, str]]:
    kept_by_cid = {cid: [m for m in ms if _uid_cmp_key(m, is_ms=is_ms, src_canon_map=src_canon_map) not in rescored_cmp_uids] for cid, ms in rescored_by_cid.items()}
    if not (_table_exists(con, existing_edges_table) or _table_exists(con, "_fused_inc_edges_overlay")):
        return [(m, ms[0]) for ms in kept_by_cid.values() for m in ms[1:]]
    kept_nodes = [m for ms in kept_by_cid.values() for m in ms]
    if len(kept_nodes) < 2:
        return []
    cmp_to_node = {_uid_cmp_key(n, is_ms=is_ms, src_canon_map=src_canon_map): n for n in kept_nodes}
    ex_by_uid: dict[str, list[dict[str, Any]]] = {}
    _lookup_existing_scored_edges(con, existing_edges_table, list(cmp_to_node), cmp_to_node, eff_uid_cols, src_canon_map, is_ms=is_ms, edges_by_uid=ex_by_uid)
    real_edges = _collect_real_intra_cluster_edges(ex_by_uid, cmp_to_node, node_to_cid, src_canon_map, is_ms=is_ms, threshold_weight=threshold_weight, same_cluster_only=True)
    return [(u, v) for u, v, _ in real_edges]


def _fetch_touched_cluster_nodes_and_edges(
    con: duckdb.DuckDBPyConnection,
    clusters_table: str,
    touched_cids: set[str],
    *,
    is_ms: bool = False,
    source_canon_map: Mapping[str, str] | None = None,
    rescored_prior_cids: AbstractSet[str] = frozenset(),
    rescored_cmp_uids: AbstractSet[str] = frozenset(),
    existing_edges_table: str = "scored_pairs",
    eff_uid_cols: Sequence[str] = (),
    threshold_weight: float = 0.0,
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    node_to_cid, intra_edges, by_cid = dict[str, str](), list[tuple[str, str]](), dict[str, list[str]]()
    if touched_cids and _table_exists(con, clusters_table):
        cl_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
        uid_sql = _clusters_uid_sql(cl_cols, is_ms=is_ms, source_canon_map=source_canon_map)
        q = f"SELECT {uid_sql}, CAST(cluster_id AS VARCHAR) FROM {su.escape_identifier(clusters_table)} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"
        for r0, r1 in con.execute(q, [list(touched_cids)]).fetchall():
            node_to_cid[u := str(r0)] = (c := str(r1))
            by_cid.setdefault(c, []).append(u)
        rescored_by_cid: dict[str, list[str]] = {}
        for cid, members in by_cid.items():
            if cid in rescored_prior_cids:
                rescored_by_cid[cid] = members
            else:
                intra_edges.extend((m, members[0]) for m in members[1:])
        if rescored_by_cid:
            intra_edges.extend(_rebuild_rescored_cluster_edges(con, rescored_by_cid, node_to_cid, rescored_cmp_uids, existing_edges_table, eff_uid_cols, dict(source_canon_map or {}), is_ms=is_ms, threshold_weight=threshold_weight))
    return node_to_cid, intra_edges


def _next_available_cid(preferred: Sequence[str], base: str, forbidden: set[str], *, check_exists: Callable[[str], bool] | None = None) -> str:
    for cand in preferred:
        if cand not in forbidden:
            forbidden.add(cand)
            return cand
    idx = 1
    while True:
        cand = f"{base}__s{idx}"
        if cand not in forbidden and (check_exists is None or not check_exists(cand)):
            forbidden.add(cand)
            return cand
        idx += 1


def _claim_multi_cids(
    comp_to_nodes: Mapping[str, list[str]],
    node_to_orig_cid: Mapping[str, str],
    singleton_ids: AbstractSet[str],
    reserved_cids: AbstractSet[str] = frozenset(),
    *,
    new_node_ids: AbstractSet[str] = frozenset(),
    check_exists: Callable[[str], bool] | None = None,
) -> tuple[dict[str, str], set[str]]:
    comp_to_cid: dict[str, str] = {}
    claimed: set[str] = set(reserved_cids)
    multi_items = [(comp, members) for comp, members in comp_to_nodes.items() if len(members) > 1]
    ordered = sorted(multi_items, key=lambda kv: (not any(m == node_to_orig_cid.get(m) for m in kv[1]), min(kv[1]), kv[0]))
    for comp, members in ordered:
        keep_orig = sorted({cid for m in members if m not in new_node_ids and (cid := node_to_orig_cid.get(m)) is not None and cid not in claimed and cid not in singleton_ids})
        any_orig = sorted({cid for m in members if (cid := node_to_orig_cid.get(m)) is not None and cid not in claimed and cid not in singleton_ids})
        preferred = [*keep_orig, *(c for c in any_orig if c not in keep_orig), *sorted(members)]
        comp_to_cid[comp] = _next_available_cid(preferred, min(members), claimed, check_exists=check_exists)
    return comp_to_cid, claimed


def _claim_singleton_cid(comp: str, members: list[str], node_to_orig_cid: Mapping[str, str], claimed: set[str], singleton_ids: AbstractSet[str], *, check_exists: Callable[[str], bool] | None = None) -> str:
    if len(members) != 1:
        return comp
    m = members[0]
    orig = node_to_orig_cid.get(m)
    preferred: list[str] = []
    if orig is not None and orig not in claimed and (orig == m or orig not in singleton_ids):
        preferred.append(orig)
    preferred.append(m)
    return _next_available_cid(preferred, m, claimed, check_exists=check_exists)


def _map_components_to_cids(
    comp_to_nodes: Mapping[str, list[str]], node_to_orig_cid: Mapping[str, str], *, reserved_cids: AbstractSet[str] = frozenset(), new_node_ids: AbstractSet[str] = frozenset(), check_exists: Callable[[str], bool] | None = None
) -> dict[str, str]:
    singleton_ids = {members[0] for members in comp_to_nodes.values() if len(members) == 1}
    comp_to_cid, claimed = _claim_multi_cids(comp_to_nodes, node_to_orig_cid, singleton_ids, reserved_cids, new_node_ids=new_node_ids, check_exists=check_exists)
    rem = [(comp, members) for comp, members in comp_to_nodes.items() if comp not in comp_to_cid]
    for comp, members in sorted(rem, key=lambda kv: (kv[1][0] in new_node_ids, kv[1][0] != node_to_orig_cid.get(kv[1][0]), kv[1][0])):
        comp_to_cid[comp] = _claim_singleton_cid(comp, members, node_to_orig_cid, claimed, singleton_ids, check_exists=check_exists)
    return comp_to_cid


def _finalize_subgraph_assignments(
    cc_rows: list[tuple[str, str]],
    subgraph_records: list[tuple[str, list[dict[str, Any]]]],
    node_to_orig_cid: dict[str, str],
    new_node_ids: set[str],
    *,
    reserved_cids: AbstractSet[str] = frozenset(),
    check_exists: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    comp_to_nodes, node_to_comp = dict[str, list[str]](), dict[str, str]()
    for node, comp in cc_rows:
        comp_to_nodes.setdefault(comp, []).append(node)
        node_to_comp[node] = comp
    comp_to_cid = _map_components_to_cids(comp_to_nodes, node_to_orig_cid, reserved_cids=reserved_cids, new_node_ids=new_node_ids, check_exists=check_exists)
    assigned = [{"unique_id": uid, "cluster_id": comp_to_cid.get(comp := node_to_comp.get(uid, uid), uid), "status": "singleton" if len(comp_to_nodes.get(comp, [uid])) <= 1 else "joined"} for uid, _ in subgraph_records]
    for m, orig_cid in node_to_orig_cid.items():
        if m not in new_node_ids and (comp_opt := node_to_comp.get(m)) is not None and (fc := comp_to_cid.get(comp_opt, orig_cid)) != orig_cid:
            assigned.append({"unique_id": m, "cluster_id": fc, "status": "merged"})
    return assigned


def _assign_subgraph_components(
    con: duckdb.DuckDBPyConnection,
    all_nodes: list[str],
    all_edges: list[tuple[str, str]],
    subgraph_records: list[tuple[str, list[dict[str, Any]]]],
    node_to_orig_cid: dict[str, str],
    new_node_ids: set[str],
    *,
    reserved_cids: AbstractSet[str] = frozenset(),
    check_exists: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    _register_arrow_temp_table(con, "_fused_inc_sg_nodes", {"unique_id": [str(n) for n in all_nodes]}, pa.schema([("unique_id", pa.string())]))
    _register_arrow_temp_table(con, "_fused_inc_sg_edges", {"unique_id_l": [str(e[0]) for e in all_edges], "unique_id_r": [str(e[1]) for e in all_edges]}, pa.schema([("unique_id_l", pa.string()), ("unique_id_r", pa.string())]))
    try:
        cluster_active_nodes_standalone(con=con, active_nodes_table="_fused_inc_sg_nodes", active_edges_table="_fused_inc_sg_edges", output_table_name="_fused_inc_cc_out")
        cc_rows = [(str(r0), str(r1)) for r0, r1 in con.execute("SELECT CAST(node_id AS VARCHAR), CAST(cluster_id AS VARCHAR) FROM _fused_inc_cc_out").fetchall()]
    finally:
        for t in ("_fused_inc_sg_nodes", "_fused_inc_sg_edges", "_fused_inc_cc_out"):
            su.drop_rel(con, t)
    seen_nodes = {n for n, _ in cc_rows}
    cc_rows.extend((str(n), str(n)) for n in all_nodes if str(n) not in seen_nodes)
    return _finalize_subgraph_assignments(cc_rows, subgraph_records, node_to_orig_cid, new_node_ids, reserved_cids=reserved_cids, check_exists=check_exists)


def _is_cross_source_pair(u: str, v: str) -> bool:
    if ":" not in u or ":" not in v:
        return True
    return u.split(":", 1)[0].lower() != v.split(":", 1)[0].lower()


def _assign_subgraph_sbl(
    con: duckdb.DuckDBPyConnection,
    all_nodes: list[str],
    weighted_edges: list[tuple[str, str, float]],
    subgraph_records: list[tuple[str, list[dict[str, Any]]]],
    node_to_orig_cid: dict[str, str],
    new_node_ids: set[str],
    *,
    seed: int = 42,
    ties_method: str = "lowest_id",
    is_ms: bool = True,
    threshold_weight: float | None = None,
    reserved_cids: AbstractSet[str] = frozenset(),
    check_exists: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    cross_edges = [(u, v, w) for u, v, w in weighted_edges if _is_cross_source_pair(u, v)]
    if not cross_edges:
        return _finalize_subgraph_assignments([(str(n), str(n)) for n in all_nodes], subgraph_records, node_to_orig_cid, new_node_ids, reserved_cids=reserved_cids, check_exists=check_exists)
    _register_arrow_temp_table(con, "_fused_inc_sg_nodes", {"unique_id": [str(n) for n in all_nodes]}, pa.schema([("unique_id", pa.string())]))
    _register_arrow_temp_table(
        con,
        "_fused_inc_sg_edges",
        {"unique_id_l": [str(e[0]) for e in cross_edges], "unique_id_r": [str(e[1]) for e in cross_edges], "match_weight": [float(e[2]) for e in cross_edges]},
        pa.schema([("unique_id_l", pa.string()), ("unique_id_r", pa.string()), ("match_weight", pa.float64())]),
    )
    try:
        cluster_single_best_links_standalone(
            con=con, nodes_table="_fused_inc_sg_nodes", edges_table="_fused_inc_sg_edges", output_table_name="_fused_inc_cc_out", seed=seed, ties_method=ties_method, is_multisource=is_ms, threshold_match_weight=threshold_weight
        )
        cc_rows = [(str(r0), str(r1)) for r0, r1 in con.execute("SELECT CAST(unique_id AS VARCHAR), CAST(cluster_id AS VARCHAR) FROM _fused_inc_cc_out").fetchall()]
    finally:
        for t in ("_fused_inc_sg_nodes", "_fused_inc_sg_edges", "_fused_inc_cc_out"):
            su.drop_rel(con, t)
    return _finalize_subgraph_assignments(cc_rows, subgraph_records, node_to_orig_cid, new_node_ids, reserved_cids=reserved_cids, check_exists=check_exists)


def _resolved_target_uid(lnk: Mapping[str, Any], is_ms: bool, source_canon_map: Mapping[str, str] | None) -> str | None:
    if (raw_t := lnk.get("target_uid")) is None:
        return None
    t_str = str(raw_t)
    if is_ms or source_canon_map:
        return _qualify_uid(t_str, _ci_get(lnk, "target_source_dataset", "source_dataset"), True, source_canon_map)
    return t_str


def _collect_subgraph_pending(
    subgraph_records: list[tuple[str, list[dict[str, Any]]]], existing_clusters: dict[str, str], *, is_ms: bool, source_canon_map: Mapping[str, str] | None
) -> tuple[set[str], set[str], list[tuple[str, str, Any, float]]]:
    touched_cids, new_ids = set[str](), set[str]()
    ex_ci = {_lower_pfx(k, is_ms=is_ms, source_canon_map=source_canon_map): v for k, v in existing_clusters.items()} if (is_ms or source_canon_map) else existing_clusters
    pending: list[tuple[str, str, Any, float]] = []
    for uid, links in subgraph_records:
        new_ids.add(uid)
        for lnk in links:
            if (t_norm := _resolved_target_uid(lnk, is_ms, source_canon_map)) is not None:
                cid = lnk.get("cluster_id") or existing_clusters.get(t_norm) or (ex_ci.get(_lower_pfx(t_norm, is_ms=is_ms, source_canon_map=source_canon_map)) if (is_ms or source_canon_map) else None)
                if cid is not None:
                    touched_cids.add(str(cid))
                pending.append((uid, t_norm, cid, float(lnk.get("match_weight") or 0.0)))
    return touched_cids, new_ids, pending


def _collect_real_intra_cluster_edges(
    ex_by_uid: Mapping[str, list[dict[str, Any]]], cmp_to_node: Mapping[str, str], node_to_orig_cid: Mapping[str, str], src_canon_map: Mapping[str, str], *, is_ms: bool, threshold_weight: float, same_cluster_only: bool = False
) -> list[tuple[str, str, float]]:
    use_cmp = is_ms or bool(src_canon_map)
    best: dict[tuple[str, str], tuple[str, str, float]] = {}
    for u_raw, links in ex_by_uid.items():
        u_k = _lower_pfx(u_raw, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else u_raw
        u_node = cmp_to_node.get(u_k)
        if u_node is None:
            continue
        for lnk in links:
            v_raw = str(lnk.get("target_uid") or "")
            v_k = _lower_pfx(v_raw, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else v_raw
            v_node = cmp_to_node.get(v_k)
            mw = float(raw_w) if (raw_w := lnk.get("match_weight")) is not None else (float(threshold_weight) + 1e-6)
            if v_node is None or u_node == v_node or (same_cluster_only and node_to_orig_cid.get(u_node) != node_to_orig_cid.get(v_node)) or mw < float(threshold_weight):
                continue
            key = (u_k, v_k) if u_k <= v_k else (v_k, u_k)
            if key not in best or mw > best[key][2]:
                best[key] = (u_node, v_node, mw) if u_k <= v_k else (v_node, u_node, mw)
    return list(best.values())


def _append_missing_fallback_edges(found: list[tuple[str, str, float]], intra_edges: Sequence[tuple[str, str]], eligible: AbstractSet[str], fallback_w: float) -> list[tuple[str, str, float]]:
    seen = {(u, v) if u <= v else (v, u) for u, v, _ in found}
    out = list(found)
    for u, v in intra_edges:
        key = (u, v) if u <= v else (v, u)
        if u in eligible and v in eligible and key not in seen:
            seen.add(key)
            out.append((u, v, fallback_w))
    return out


def _lookup_intra_edge_weights(
    con: duckdb.DuckDBPyConnection,
    existing_edges_table: str,
    intra_edges: list[tuple[str, str]],
    node_to_orig_cid: Mapping[str, str],
    eff_uid_cols: Sequence[str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    threshold_weight: float,
    rescored_cmp_uids: AbstractSet[str] = frozenset(),
) -> list[tuple[str, str, float]]:
    fallback_w = float(threshold_weight) + 1e-6
    if not node_to_orig_cid:
        return []
    has_existing = _table_exists(con, existing_edges_table)
    if not (has_existing or _table_exists(con, "_fused_inc_edges_overlay")):
        return [(u, v, fallback_w) for u, v in intra_edges]
    use_cmp = is_ms or bool(src_canon_map)
    cmp_to_node = {k: n for n in node_to_orig_cid if (k := (_lower_pfx(n, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else n)) not in rescored_cmp_uids}
    if len(cmp_to_node) < 2:
        return []
    ex_by_uid: dict[str, list[dict[str, Any]]] = {}
    _lookup_existing_scored_edges(con, existing_edges_table, list(cmp_to_node), cmp_to_node, eff_uid_cols, src_canon_map, is_ms=is_ms, edges_by_uid=ex_by_uid)
    found = _collect_real_intra_cluster_edges(ex_by_uid, cmp_to_node, node_to_orig_cid, src_canon_map, is_ms=is_ms, threshold_weight=threshold_weight, same_cluster_only=False)
    return found if has_existing else _append_missing_fallback_edges(found, intra_edges, set(cmp_to_node.values()), fallback_w)


def _norm_pair_key(u: str, v: str, *, is_ms: bool, src_canon_map: Mapping[str, str] | None) -> tuple[str, str]:
    use_cmp = is_ms or bool(src_canon_map)
    ku = _lower_pfx(u, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else u
    kv = _lower_pfx(v, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else v
    return (ku, kv) if ku <= kv else (kv, ku)


def _load_subgraph_mlcl_constraints(
    store: ProjectStore | None, all_nodes: Sequence[str], *, is_ms: bool, source_canon_map: Mapping[str, str] | None, is_link_only: bool, cfg: Mapping[str, Any] | None
) -> tuple[set[tuple[str, str]], list[tuple[str, str]]]:
    if store is None or not all_nodes:
        return set(), []
    from .runner import resolve_store_mlcl_pairs

    eff_canon = dict(source_canon_map or {})
    cl_pairs, ml_pairs = resolve_store_mlcl_pairs(store, eff_canon, has_ms=is_ms, use_sbl=is_link_only, eff_cfg=cfg)
    if not cl_pairs and not ml_pairs:
        return set(), []
    use_cmp = is_ms or bool(eff_canon)
    node_by_cmp = {(_lower_pfx(n, is_ms=is_ms, source_canon_map=eff_canon) if use_cmp else n): n for n in all_nodes}
    cl_keys = {_norm_pair_key(u, v, is_ms=is_ms, src_canon_map=eff_canon) for u, v in cl_pairs}
    active_ml: list[tuple[str, str]] = []
    for u, v in ml_pairs:
        ku, kv = _norm_pair_key(u, v, is_ms=is_ms, src_canon_map=eff_canon)
        if (nu := node_by_cmp.get(ku)) is not None and (nv := node_by_cmp.get(kv)) is not None and nu != nv:
            active_ml.append((nu, nv))
    return cl_keys, active_ml


def _apply_mlcl_to_weighted_edges(
    edges: Sequence[tuple[str, str, float]], cl_keys: AbstractSet[tuple[str, str]], active_ml: Sequence[tuple[str, str]], *, is_ms: bool, source_canon_map: Mapping[str, str] | None, threshold_weight: float
) -> list[tuple[str, str, float]]:
    if not cl_keys and not active_ml:
        return list(edges)
    ml_keys = {_norm_pair_key(u, v, is_ms=is_ms, src_canon_map=source_canon_map) for u, v in active_ml}
    drop_keys = cl_keys | ml_keys
    kept = [(u, v, w) for u, v, w in edges if _norm_pair_key(u, v, is_ms=is_ms, src_canon_map=source_canon_map) not in drop_keys]
    if not active_ml:
        return kept
    max_w = max((w for _, _, w in kept), default=0.0)
    tau = float(threshold_weight)
    ml_w = max(tau, 2.0 * max_w - tau, 0.0) + 1e5
    return [*kept, *((u, v, ml_w) for u, v in active_ml)]


def _apply_mlcl_to_unweighted_edges(edges: Sequence[tuple[str, str]], cl_keys: AbstractSet[tuple[str, str]], active_ml: Sequence[tuple[str, str]], *, is_ms: bool, source_canon_map: Mapping[str, str] | None) -> list[tuple[str, str]]:
    if not cl_keys and not active_ml:
        return list(edges)
    kept = [(u, v) for u, v in edges if _norm_pair_key(u, v, is_ms=is_ms, src_canon_map=source_canon_map) not in cl_keys]
    return [*kept, *active_ml]


def _fetch_untouched_colliding_cids(con: duckdb.DuckDBPyConnection, clusters_table: str, candidates: AbstractSet[str], touched_cids: AbstractSet[str]) -> set[str]:
    if not candidates or not _table_exists(con, clusters_table):
        return set()
    q_cl = su.escape_identifier(clusters_table)
    if touched_cids:
        q = f"SELECT DISTINCT CAST(cluster_id AS VARCHAR) FROM {q_cl} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[])) AND CAST(cluster_id AS VARCHAR) NOT IN (SELECT UNNEST(?::VARCHAR[]))"
        rows = con.execute(q, [list(candidates), list(touched_cids)]).fetchall()
    else:
        q = f"SELECT DISTINCT CAST(cluster_id AS VARCHAR) FROM {q_cl} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"
        rows = con.execute(q, [list(candidates)]).fetchall()
    return {str(r[0]) for r in rows}


def _make_cid_exists_checker(con: duckdb.DuckDBPyConnection, clusters_table: str) -> Callable[[str], bool] | None:
    if not _table_exists(con, clusters_table):
        return None
    q_cl = su.escape_identifier(clusters_table)
    return lambda cand: con.execute(f"SELECT 1 FROM {q_cl} WHERE CAST(cluster_id AS VARCHAR) = ? LIMIT 1", [cand]).fetchone() is not None


def _recluster_induced_subgraph(
    con: duckdb.DuckDBPyConnection,
    subgraph_records: list[tuple[str, list[dict[str, Any]]]],
    existing_clusters: dict[str, str],
    clusters_table: str,
    *,
    is_ms: bool = False,
    source_canon_map: Mapping[str, str] | None = None,
    is_link_only: bool = False,
    existing_edges_table: str = "scored_pairs",
    eff_uid_cols: Sequence[str] = (),
    threshold_weight: float = 0.0,
    cfg: Mapping[str, Any] | None = None,
    extra_touched_cids: AbstractSet[str] = frozenset(),
    rescored_prior_cids: AbstractSet[str] = frozenset(),
    rescored_cmp_uids: AbstractSet[str] = frozenset(),
    exclude_nodes: AbstractSet[str] = frozenset(),
    reserved_cids: AbstractSet[str] = frozenset(),
    store: ProjectStore | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    touched_cids, new_ids, pending = _collect_subgraph_pending(subgraph_records, existing_clusters, is_ms=is_ms, source_canon_map=source_canon_map)
    touched_cids |= set(extra_touched_cids)
    node_to_orig_cid, intra_edges = _fetch_touched_cluster_nodes_and_edges(
        con,
        clusters_table,
        touched_cids,
        is_ms=is_ms,
        source_canon_map=source_canon_map,
        rescored_prior_cids=rescored_prior_cids,
        rescored_cmp_uids=rescored_cmp_uids,
        existing_edges_table=existing_edges_table,
        eff_uid_cols=eff_uid_cols,
        threshold_weight=threshold_weight,
    )
    if exclude_nodes:
        node_to_orig_cid = {k: v for k, v in node_to_orig_cid.items() if _uid_cmp_key(k, is_ms=is_ms, src_canon_map=source_canon_map) not in exclude_nodes and k not in exclude_nodes}
        intra_edges = [(u, v) for u, v in intra_edges if u in node_to_orig_cid and v in node_to_orig_cid]
    orig_ci = {_lower_pfx(k, is_ms=is_ms, source_canon_map=source_canon_map): k for k in node_to_orig_cid} if (is_ms or source_canon_map) else {}
    extra_nodes, incoming_edges, incoming_weighted = set[str](), list[tuple[str, str]](), list[tuple[str, str, float]]()
    for uid, t_norm, cid, mw in pending:
        t_uid = orig_ci.get(_lower_pfx(t_norm, is_ms=is_ms, source_canon_map=source_canon_map), t_norm) if orig_ci else t_norm
        incoming_edges.append((uid, t_uid))
        incoming_weighted.append((uid, t_uid, mw))
        extra_nodes.add(t_uid)
        if cid is not None:
            node_to_orig_cid.setdefault(t_uid, str(cid))
    all_nodes = list(new_ids | extra_nodes | set(node_to_orig_cid.keys()))
    cand_cids = set(all_nodes) | set(node_to_orig_cid.values())
    eff_reserved = set(reserved_cids) | _fetch_untouched_colliding_cids(con, clusters_table, cand_cids, touched_cids)
    check_exists = _make_cid_exists_checker(con, clusters_table)
    cl_keys, active_ml = _load_subgraph_mlcl_constraints(store, all_nodes, is_ms=is_ms, source_canon_map=source_canon_map, is_link_only=is_link_only, cfg=cfg)
    if is_link_only:
        intra_w = _lookup_intra_edge_weights(con, existing_edges_table, intra_edges, node_to_orig_cid, eff_uid_cols, dict(source_canon_map or {}), is_ms=is_ms, threshold_weight=float(threshold_weight), rescored_cmp_uids=rescored_cmp_uids)
        edges_w = _apply_mlcl_to_weighted_edges(incoming_weighted + intra_w, cl_keys, active_ml, is_ms=is_ms, source_canon_map=source_canon_map, threshold_weight=float(threshold_weight))
        ties = str((cfg or {}).get("ties_method") or "lowest_id")
        return _assign_subgraph_sbl(
            con,
            all_nodes,
            edges_w,
            subgraph_records,
            node_to_orig_cid,
            new_ids,
            seed=su.resolve_project_seed(cfg),
            ties_method=ties,
            is_ms=is_ms,
            threshold_weight=float(threshold_weight),
            reserved_cids=eff_reserved,
            check_exists=check_exists,
        ), touched_cids
    all_edges = _apply_mlcl_to_unweighted_edges(incoming_edges + intra_edges, cl_keys, active_ml, is_ms=is_ms, source_canon_map=source_canon_map)
    if not all_edges:
        return _finalize_subgraph_assignments([(str(n), str(n)) for n in all_nodes], subgraph_records, node_to_orig_cid, new_ids, reserved_cids=eff_reserved, check_exists=check_exists), touched_cids
    return _assign_subgraph_components(con, all_nodes, all_edges, subgraph_records, node_to_orig_cid, new_ids, reserved_cids=eff_reserved, check_exists=check_exists), touched_cids


def _discover_existing_entity_tables(con: duckdb.DuckDBPyConnection, store: ProjectStore | None, cfg: Mapping[str, Any] | None = None) -> list[str]:
    _check_con_cancelled(con)
    tables: list[str] = []
    eff_cfg = cfg if cfg is not None else (store.read_config() if (store is not None and hasattr(store, "read_config")) else None)
    if eff_cfg is not None:
        tables.extend(t for t in su.resolve_input_tables(con, {**eff_cfg, "_skip_delta_union": True}).values() if t not in tables)
        for s in eff_cfg.get("sources") or ():
            if not isinstance(s, Mapping):
                continue
            sn = str(s.get("name") or "").strip()
            raw_t = str(s.get("table") or "").strip()
            cands = [c for c in (f"norm_{sn}" if sn else "", f"src_{sn}" if sn else "", raw_t, sn) if c]
            if not any(c in tables for c in cands) and (hit := next((c for c in cands if su.table_exists(con, c)), None)):
                tables.append(hit)
    names = [str(r[0]) for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' AND (LOWER(table_name) LIKE 'norm_%' OR LOWER(table_name) LIKE 'src_%')").fetchall()]
    norm_bases = {_strip_src_pfx(t).lower() for t in names if t.lower().startswith("norm_")}
    tables.extend(t for t in names if t.lower().startswith("norm_") and t not in tables)
    tables.extend(t for t in names if t.lower().startswith("src_") and _strip_src_pfx(t).lower() not in norm_bases and t not in tables)
    return tables


def _effective_source_canon_map(con: duckdb.DuckDBPyConnection, store: ProjectStore | None, cfg: Mapping[str, Any] | None = None) -> dict[str, str]:
    eff_cfg = cfg if cfg is not None else (store.read_config() if (store is not None and hasattr(store, "read_config")) else None)
    eff_canon: dict[str, str] = {}
    tbl_src_map = {tbl.lower(): src for src, tbl in su.resolve_input_tables(con, eff_cfg).items() if tbl} if eff_cfg else {}
    for tbl in _discover_existing_entity_tables(con, store, eff_cfg):
        raw_src = _strip_src_pfx(tbl_src_map.get(tbl.lower()) or tbl)
        eff_canon.setdefault(raw_src.lower(), raw_src)
        eff_canon.setdefault(_strip_src_pfx(tbl).lower(), raw_src)
    eff_canon.update(_configured_source_canon_map(eff_cfg))
    return eff_canon


def _is_string_sql_type(ctype: str) -> bool:
    u = ctype.strip().upper()
    return any(tok in u for tok in ("CHAR", "TEXT", "STRING"))


def _ci_record_val(row: Mapping[str, Any], col_name: str) -> Any:
    if col_name in row:
        return row[col_name]
    clow = col_name.lower()
    for k, v in row.items():
        if str(k).lower() == clow:
            return v
    if clow.endswith("__clean"):
        return _ci_record_val(row, col_name[:-7])
    return None


def _coerce_pyarrow_col(vals: list[object], ctype: str) -> list[object]:
    if _is_string_sql_type(ctype):
        return [None if v is None else str(v) for v in vals]
    types = {type(v) for v in vals if v is not None}
    if len(types) > 1 and not types <= {int, float}:
        return [None if v is None else str(v) for v in vals]
    return vals


def _load_incremental_model_settings(store: ProjectStore | None, cfg: Mapping[str, Any] | None, model_version: str) -> dict[str, Any] | None:
    if store is not None and hasattr(store, "get_sqlite_session"):
        with contextlib.suppress(Exception), store.get_sqlite_session() as sess:
            mv = next((m for v in _model_version_variants(model_version) if (m := sess.get(ModelVersion, v)) is not None), None)
            if mv is None:
                mv = sess.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True))) or sess.scalar(select(ModelVersion).order_by(ModelVersion.created_at.desc()))
            if mv is not None and mv.settings_json.get("comparisons"):
                return {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}
    if cfg and cfg.get("comparisons"):
        return {"comparisons": list(cfg["comparisons"]), "blocking_rules_to_generate_predictions": list(cfg.get("blocking") or [])}
    return None


def _resolve_incremental_link_type(settings: Mapping[str, Any] | None, cfg: Mapping[str, Any] | None, *, is_ms: bool, n_tables: int) -> str:
    if not is_ms and n_tables <= 1:
        return "dedupe_only"
    raw_lt = (settings or {}).get("link_type") or (cfg or {}).get("link_mode")
    if isinstance(raw_lt, str) and raw_lt.strip():
        norm = su.normalize_link_mode(raw_lt, default="link_and_dedupe")
        if norm == "link":
            return "link_only"
        if norm in ("dedupe", "dedupe_only"):
            return "link_and_dedupe" if is_ms else "dedupe_only"
        if norm in ("link_only", "link_and_dedupe"):
            return norm
    return su.resolve_link_type(dict(cfg or {}), max(2, n_tables)) if is_ms else "dedupe_only"


def _src_col_fallback_expr(cname: str, ctype: str, s_lmap: Mapping[str, tuple[str, str]], alias: str) -> str:
    clow = cname.lower()
    hit = s_lmap.get(clow) or (s_lmap.get(clow[:-7]) if clow.endswith("__clean") else None)
    qc = su.escape_identifier(cname)
    if hit is None:
        return f"NULL::{ctype} AS {qc}"
    raw_c, raw_t = hit
    qraw = f"{alias}.{su.escape_identifier(raw_c)}"
    if raw_t.strip().upper() != ctype.strip().upper():
        return f"TRY_CAST({qraw} AS {ctype}) AS {qc}"
    return f"{qraw} AS {qc}"


def _compile_src_stem_macros(con: duckdb.DuckDBPyConnection, store: ProjectStore | None, cfg: Mapping[str, Any] | None, src_stem: str, rcols: Sequence[str], target_tbl: str, unscored: Sequence[dict[str, Any]] = ()) -> bool:
    eff_macros = _select_applicable_macros(cfg, rcols, unscored)
    if not eff_macros:
        return False
    from fused_engine.libraries import SynonymStore
    from fused_engine.normalize import materialize_table_macros

    syn = SynonymStore(store) if (store is not None and hasattr(store, "project_dir")) else None
    materialize_table_macros(con, src_stem, eff_macros, list(rcols), syn, target_table=target_tbl)
    return True


def _maybe_normalize_existing_src_tbl(con: duckdb.DuckDBPyConnection, store: ProjectStore | None, cfg: Mapping[str, Any] | None, tbl: str, idx: int, tok: str, created_tbls: list[str]) -> str:
    if not tbl.lower().startswith("src_"):
        return tbl
    rcols = [c for c in su.describe_cols(con, tbl) if c != "__row"]
    norm_tmp = f"_fused_inc_exn_{idx}_{tok}"
    if rcols and _compile_src_stem_macros(con, store, cfg, tbl[4:], rcols, norm_tmp):
        created_tbls.append(norm_tmp)
        return norm_tmp
    return tbl


def _unshadowed_src_select_sql(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore | None,
    norm_tbl: str,
    norm_uid: str,
    canon_src: str,
    union_cols: Mapping[str, tuple[str, str]],
    cfg: Mapping[str, Any] | None,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    uid_col: str,
    tok: str,
    idx: int,
    created_tbls: list[str],
) -> str | None:
    if not norm_tbl.lower().startswith("norm_") or not _table_exists(con, src_tbl := f"src_{norm_tbl[5:]}"):
        return None
    s_uid = su.resolve_unique_id_col(con, src_tbl, cfg=cfg, source_name=canon_src)
    q_src, q_norm = su.escape_identifier(src_tbl), su.escape_identifier(norm_tbl)
    anti_pred = f"CAST(s.{su.escape_identifier(s_uid)} AS VARCHAR) = CAST(n.{su.escape_identifier(norm_uid)} AS VARCHAR)"
    if con.execute(f"SELECT 1 FROM {q_src} s ANTI JOIN {q_norm} n ON {anti_pred} LIMIT 1").fetchone() is None:
        return None
    s_cols_types = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {q_src}").fetchall()]
    rcols = [c for c, _ in s_cols_types if c != "__row"]
    unsh_stem = f"_fused_inc_unsh_{idx}_{tok}"
    unsh_src = f"src_{unsh_stem}"
    unsh_norm = f"norm_{unsh_stem}"
    raw_sel = ", ".join(f"s.{su.escape_identifier(c)}" for c in rcols)
    con.execute(f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(unsh_src)} AS SELECT {raw_sel} FROM {q_src} s ANTI JOIN {q_norm} n ON {anti_pred}")
    created_tbls.append(unsh_src)
    read_tbl = unsh_src
    if rcols and _compile_src_stem_macros(con, store, cfg, unsh_stem, rcols, unsh_norm):
        created_tbls.append(unsh_norm)
        read_tbl = unsh_norm
        s_cols_types = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {su.escape_identifier(read_tbl)}").fetchall()]
    s_lmap = {c.lower(): (c, ct) for c, ct in s_cols_types}
    q_suid = f"s.{su.escape_identifier(s_uid)}"
    uid_expr = _qualify_uid_sql(q_suid, su.sql_str(canon_src), src_canon_map) if is_ms else f"CAST({q_suid} AS VARCHAR)"
    src_expr = f"COALESCE(NULLIF(TRIM(CAST(s.source_dataset AS VARCHAR)), ''), {su.sql_str(canon_src)})" if "source_dataset" in s_lmap else su.sql_str(canon_src)
    projs = [f"{uid_expr} AS {su.escape_identifier(uid_col)}", f"{src_expr} AS source_dataset", *(_src_col_fallback_expr(cname, ctype, s_lmap, "s") for cname, ctype in union_cols.values())]
    return f"SELECT {', '.join(projs)} FROM {su.escape_identifier(read_tbl)} s"


def _build_existing_splink_views(
    con: duckdb.DuckDBPyConnection, store: ProjectStore | None, ent_tbls: Sequence[str], cfg: Mapping[str, Any] | None, src_canon_map: Mapping[str, str], *, is_ms: bool, uid_col: str, tok: str
) -> tuple[dict[str, str], dict[str, tuple[str, str]], list[str], list[str]]:
    valid_tbls = [t for t in ent_tbls if _table_exists(con, t)]
    if not valid_tbls:
        return {}, {}, [], []
    tbl_src_map = {t.lower(): s for s, t in su.resolve_input_tables(con, cfg).items()} if cfg else {}
    attr_desc: dict[str, list[tuple[str, str]]] = {}
    meta_by_tbl: dict[str, tuple[str, str, str, set[str]]] = {}
    created_tbls: list[str] = []
    eff_tbls: list[str] = []
    for idx, orig_tbl in enumerate(valid_tbls):
        raw_src = _strip_src_pfx(tbl_src_map.get(orig_tbl.lower(), orig_tbl))
        canon_src = src_canon_map.get(raw_src.lower(), raw_src)
        tbl = _maybe_normalize_existing_src_tbl(con, store, cfg, orig_tbl, idx, tok, created_tbls)
        eff_tbls.append(tbl)
        tbl_uid = su.resolve_unique_id_col(con, tbl, cfg=cfg, source_name=canon_src)
        cols_types = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {su.escape_identifier(tbl)}").fetchall()]
        attr_desc[tbl] = [(c, ct) for c, ct in cols_types if c.lower() not in _META_RECORD_COLS and c.lower() != tbl_uid.lower()]
        meta_by_tbl[tbl] = (orig_tbl, canon_src, tbl_uid, {c.lower() for c, _ in cols_types})
    union_cols = widened_union_cols(con, eff_tbls, attr_desc)
    views: dict[str, str] = {}
    created: list[str] = []
    q_uid_out = su.escape_identifier(uid_col)
    for idx, tbl in enumerate(eff_tbls):
        orig_tbl, canon_src, tbl_uid, cset = meta_by_tbl[tbl]
        q_tuid = su.escape_identifier(tbl_uid)
        uid_expr = _qualify_uid_sql(q_tuid, su.sql_str(canon_src), src_canon_map) if is_ms else f"CAST({q_tuid} AS VARCHAR)"
        src_expr = f"COALESCE(NULLIF(TRIM(CAST(source_dataset AS VARCHAR)), ''), {su.sql_str(canon_src)})" if "source_dataset" in cset else su.sql_str(canon_src)
        projs = [f"{uid_expr} AS {q_uid_out}", f"{src_expr} AS source_dataset", *union_proj_exprs(union_cols, attr_desc[tbl])]
        base_sql = f"SELECT {', '.join(projs)} FROM {su.escape_identifier(tbl)}"
        if extra_sql := _unshadowed_src_select_sql(con, store, orig_tbl, tbl_uid, canon_src, union_cols, cfg, src_canon_map, is_ms=is_ms, uid_col=uid_col, tok=tok, idx=idx, created_tbls=created_tbls):
            base_sql = f"{base_sql} UNION ALL {extra_sql}"
        vn = f"_fused_inc_ex_{idx}_{tok}"
        con.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(vn)} AS {base_sql}")
        views[canon_src if canon_src not in views else f"{canon_src}_{idx}"] = vn
        created.append(vn)
    if not is_ms and len(views) > 1:
        union_vn = f"_fused_inc_ex_all_{tok}"
        union_sql = " UNION ALL ".join(su.project_select_sql(con, vn) for vn in created)
        con.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(union_vn)} AS {union_sql}")
        created.append(union_vn)
        views = {"existing": union_vn}
    return views, union_cols, created, created_tbls


def _raw_unscored_attr_names(unscored: Sequence[dict[str, Any]], uid_col: str) -> list[str]:
    reserved = {uid_col.lower(), "source_dataset"}
    names: dict[str, str] = {}
    for rec in unscored:
        for k in rec:
            ks = str(k)
            if ks.lower() not in reserved and ks.lower() not in names:
                names[ks.lower()] = ks
    return list(names.values())


def _select_applicable_macros(cfg: Mapping[str, Any] | None, rcols: Sequence[str], unscored: Sequence[dict[str, Any]]) -> list[MacroDefinition]:
    raw_macros = cfg.get("macros") if isinstance(cfg, Mapping) else None
    if not isinstance(raw_macros, list) or not raw_macros:
        return []
    from fused_engine.normalize import MacroCompiler

    parsed: list[MacroDefinition] = []
    for m in raw_macros:
        with contextlib.suppress(Exception):
            parsed.append(m if isinstance(m, MacroDefinition) else MacroDefinition.model_validate(m))
    populated_low = {str(k).lower() for r in unscored for k, v in r.items() if v is not None}
    avail = set(rcols)
    eff: list[MacroDefinition] = []
    for m in MacroCompiler.sort_macros_topologically(parsed):
        if m.output_column.lower() != m.input_column.lower() and m.output_column.lower() in populated_low and m.input_column not in avail:
            continue
        if m.input_column in avail:
            eff.append(m)
            avail.add(m.output_column)
    return eff


def _materialize_new_base_table(
    con: duckdb.DuckDBPyConnection, store: ProjectStore | None, cfg: Mapping[str, Any] | None, unscored: Sequence[dict[str, Any]], *, uid_col: str, qual_u_list: list[str], src_list: list[str], tok: str
) -> tuple[str, str, list[str]]:
    raw_attr_cols = _raw_unscored_attr_names(unscored, uid_col)
    pdata: dict[str, list[Any]] = {uid_col: qual_u_list, "source_dataset": src_list}
    for cname in raw_attr_cols:
        pdata[cname] = _coerce_pyarrow_col([_ci_record_val(r, cname) for r in unscored], "")
    raw_arrow = f"_fused_inc_new_raw_{tok}"
    src_stem = f"_fused_inc_d_{tok}"
    src_tbl = f"src_{src_stem}"
    norm_tbl = f"norm_{src_stem}"
    con.register(raw_arrow, pa.Table.from_pydict(pdata))
    rcols = [uid_col, "source_dataset", *raw_attr_cols]
    col_sql = ", ".join(su.escape_identifier(c) for c in rcols)
    con.execute(f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(src_tbl)} AS SELECT {col_sql} FROM {su.escape_identifier(raw_arrow)}")
    created_tbls = [src_tbl]
    if _compile_src_stem_macros(con, store, cfg, src_stem, rcols, norm_tbl, unscored):
        created_tbls.append(norm_tbl)
        return norm_tbl, raw_arrow, created_tbls
    return src_tbl, raw_arrow, created_tbls


def _build_new_splink_view(
    con: duckdb.DuckDBPyConnection,
    unscored: Sequence[dict[str, Any]],
    union_cols: Mapping[str, tuple[str, str]],
    *,
    store: ProjectStore | None = None,
    cfg: Mapping[str, Any] | None = None,
    uid_col: str,
    eff_uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    is_ms: bool,
    tok: str,
) -> tuple[str, str, dict[str, str], dict[str, tuple[str, str]], list[str]]:
    qual_u_list, src_list = list[str](), list[str]()
    q_to_raw: dict[str, str] = {}
    for rec in unscored:
        raw_u = str(u) if (u := _extract_uid(rec, eff_uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is not None else ""
        rec_src = _ci_get(rec, "source_dataset")
        qual_u = _qualify_uid(raw_u, rec_src, is_ms, src_canon_map) if raw_u else ""
        src_raw = _strip_src_pfx(str(rec_src).strip()) if rec_src is not None and str(rec_src).strip() else ""
        canon_s = src_canon_map.get(src_raw.lower(), src_raw) if src_raw else "delta"
        qual_u_list.append(qual_u)
        src_list.append(canon_s)
        if qual_u:
            q_to_raw[qual_u] = raw_u
            q_to_raw[_lower_pfx(qual_u, is_ms=is_ms, source_canon_map=src_canon_map)] = raw_u
    base_tbl, raw_name, created_tbls = _materialize_new_base_table(con, store, cfg, unscored, uid_col=uid_col, qual_u_list=qual_u_list, src_list=src_list, tok=tok)
    b_desc = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {su.escape_identifier(base_tbl)}").fetchall()]
    b_lmap = {c.lower(): (c, ct if ct.strip().upper() != "SQLNULL" else "VARCHAR") for c, ct in b_desc}
    eff_union = dict(union_cols)
    if not eff_union:
        skip = _META_RECORD_COLS | {uid_col.lower(), *(u.lower() for u in eff_uid_cols)}
        eff_union = {c.lower(): (c, ct) for c, ct in b_lmap.values() if c.lower() not in skip}
    projs = [f"n.{su.escape_identifier(uid_col)}", "n.source_dataset", *(_src_col_fallback_expr(cname, ctype, b_lmap, "n") for cname, ctype in eff_union.values())]
    view_name = f"_fused_inc_new_{tok}"
    con.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(view_name)} AS SELECT {', '.join(projs)} FROM {su.escape_identifier(base_tbl)} n")
    return view_name, raw_name, q_to_raw, eff_union, created_tbls


def _build_fallback_splink_settings(union_cols: Mapping[str, tuple[str, str]], unscored: Sequence[dict[str, Any]], *, link_type: str, uid_col: str) -> dict[str, Any]:
    col_set = set(union_cols)
    active = [
        (cname, ctype)
        for clow, (cname, ctype) in union_cols.items()
        if not (clow.endswith("__clean") and clow.removesuffix("__clean") in col_set) and any(_ci_record_val(r, cname) is not None and str(_ci_record_val(r, cname)).strip() != "" for r in unscored)
    ]
    comps: list[dict[str, Any]] = []
    brs: list[Any] = []
    for cname, ctype in active:
        q = su.escape_identifier(cname)
        if _is_string_sql_type(ctype):
            cmp_obj: Any = cl.JaroWinklerAtThresholds(cname, [0.88]).get_comparison("duckdb")
            comps.append(cast("dict[str, Any]", cmp_obj.as_dict()))
            brs.append(brl.CustomRule(f"substr(LOWER(NULLIF(TRIM(CAST(l.{q} AS VARCHAR)), '')), 1, 3) = substr(LOWER(NULLIF(TRIM(CAST(r.{q} AS VARCHAR)), '')), 1, 3)"))
        else:
            cmp_obj_ex: Any = cl.ExactMatch(cname).get_comparison("duckdb")
            comps.append(cast("dict[str, Any]", cmp_obj_ex.as_dict()))
            brs.append(brl.block_on(cname))
    return {"link_type": link_type, "unique_id_column_name": uid_col, "probability_two_random_records_match": 0.01, "comparisons": comps, "blocking_rules_to_generate_predictions": brs}


def _create_inc_tf_temp_table(con: duckdb.DuckDBPyConnection, ex_views: Mapping[str, str], col: str, tf_view: str, tmp_tf: str) -> bool:
    sources = [v for v in ex_views.values() if col.lower() in {c.lower() for c in su.describe_cols(con, v)}]
    if not sources:
        return False
    qc = su.escape_identifier(col)
    union_q = " UNION ALL ".join(f"SELECT {qc} FROM {su.escape_identifier(v)}" for v in sources)
    tf_sql = f"SELECT {qc}, CAST(COUNT(*) AS DOUBLE) / NULLIF(CAST(SUM(COUNT(*)) OVER () AS DOUBLE), 0.0) AS {su.escape_identifier(tf_view)} FROM ({union_q}) WHERE {qc} IS NOT NULL GROUP BY {qc}"
    con.execute(f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(tmp_tf)} AS {tf_sql}")
    return True


def _ensure_incremental_tf_lookups(con: duckdb.DuckDBPyConnection, linker: Any, ex_views: Mapping[str, str], tf_sdfs: list[Any], temp_tf_tbls: list[str]) -> None:
    for raw_col in _c.linker_tf_column_names(linker):
        col = su.unquote_identifier(raw_col)
        if not su.SAFE_IDENTIFIER_REGEX.match(col):
            continue
        tf_view = f"tf_{col}"
        tmp_tf = f"_fused_inc_tf_{col}"
        if _table_exists(con, tf_view):
            tf_sdfs.append(_c.register_linker_tf_lookup(linker, con, tf_view, col))
        elif _table_exists(con, tmp_tf):
            tf_sdfs.append(_c.register_linker_tf_lookup(linker, con, tmp_tf, col))
        elif ex_views and _create_inc_tf_temp_table(con, ex_views, col, tf_view, tmp_tf):
            temp_tf_tbls.append(tmp_tf)
            tf_sdfs.append(_c.register_linker_tf_lookup(linker, con, tmp_tf, col))


def _bare_from_qualified(qual_u: str, canon_src: str, raw_u: str, *, is_ms: bool) -> str:
    if is_ms and ":" in qual_u:
        pfx, rest = qual_u.split(":", 1)
        if pfx.lower() == canon_src.lower():
            return rest
    return raw_u


def _record_pair_in_edges_by_uid(edges_by_uid: dict[str, list[dict[str, Any]]], q_to_raw: Mapping[str, str], ul: str, ul_cmp: str, ur: str, ur_cmp: str, mw_f: float, src_canon_map: Mapping[str, str], *, is_ms: bool, within: bool) -> None:
    if within:
        _upsert_edge_link(edges_by_uid, q_to_raw.get(ur_cmp, q_to_raw.get(ur, ur)), ul, mw_f, src_canon_map, is_ms=is_ms, keep_max=True)
        _upsert_edge_link(edges_by_uid, q_to_raw.get(ul_cmp, q_to_raw.get(ul, ul)), ur, mw_f, src_canon_map, is_ms=is_ms, keep_max=True)
        return
    r_new = ur_cmp in q_to_raw or ur in q_to_raw
    l_new = ul_cmp in q_to_raw or ul in q_to_raw
    if r_new or not l_new:
        _upsert_edge_link(edges_by_uid, q_to_raw.get(ur_cmp, q_to_raw.get(ur, ur)), ul, mw_f, src_canon_map, is_ms=is_ms, keep_max=True)
    elif l_new:
        _upsert_edge_link(edges_by_uid, q_to_raw.get(ul_cmp, q_to_raw.get(ul, ul)), ur, mw_f, src_canon_map, is_ms=is_ms, keep_max=True)


def _record_scored_sdf_edges(
    con: duckdb.DuckDBPyConnection,
    sdf: Any,
    *,
    uid_col: str,
    is_ms: bool,
    is_link_only: bool = False,
    src_canon_map: Mapping[str, str],
    q_to_raw: Mapping[str, str],
    edges_by_uid: dict[str, list[dict[str, Any]]],
    within: bool,
    persisted_rows: list[tuple[str, str, str, str, str, str, float, float]],
    default_src: str = "default",
) -> None:
    if sdf is None:
        return
    pt = su.escape_identifier(sdf.physical_name)
    cols = {c.lower(): c for c in su.describe_cols(con, sdf.physical_name)}
    ul_c = cols.get(f"{uid_col.lower()}_l") or cols.get("unique_id_l")
    ur_c = cols.get(f"{uid_col.lower()}_r") or cols.get("unique_id_r")
    if not ul_c or not ur_c:
        return
    sl_c, sr_c, mp_c = cols.get("source_dataset_l"), cols.get("source_dataset_r"), cols.get("match_probability")
    sl_sql = f"CAST({su.escape_identifier(sl_c)} AS VARCHAR)" if sl_c else "NULL::VARCHAR"
    sr_sql = f"CAST({su.escape_identifier(sr_c)} AS VARCHAR)" if sr_c else "NULL::VARCHAR"
    mp_sql = f"CAST({su.escape_identifier(mp_c)} AS DOUBLE)" if mp_c else "NULL::DOUBLE"
    rows = con.execute(f"SELECT CAST({su.escape_identifier(ul_c)} AS VARCHAR), CAST({su.escape_identifier(ur_c)} AS VARCHAR), {sl_sql}, {sr_sql}, COALESCE(match_weight, 0.0)::DOUBLE, {mp_sql} FROM {pt}").fetchall()
    for ul_raw, ur_raw, sl_raw, sr_raw, mw, mp in rows:
        sl_s = _strip_src_pfx(str(sl_raw).strip()) if sl_raw is not None and str(sl_raw).strip() else default_src
        sr_s = _strip_src_pfx(str(sr_raw).strip()) if sr_raw is not None and str(sr_raw).strip() else default_src
        sl_can = src_canon_map.get(sl_s.lower(), sl_s)
        sr_can = src_canon_map.get(sr_s.lower(), sr_s)
        ul = _qualify_uid(str(ul_raw), sl_can, is_ms, src_canon_map) if is_ms else str(ul_raw)
        ur = _qualify_uid(str(ur_raw), sr_can, is_ms, src_canon_map) if is_ms else str(ur_raw)
        ul_cmp = _lower_pfx(ul, is_ms=is_ms, source_canon_map=src_canon_map) if is_ms else ul
        ur_cmp = _lower_pfx(ur, is_ms=is_ms, source_canon_map=src_canon_map) if is_ms else ur
        if ul_cmp == ur_cmp or (is_link_only and sl_can.lower() == sr_can.lower()):
            continue
        mw_f = float(mw or 0.0)
        mp_f = float(mp) if mp is not None else 1.0 / (1.0 + math.pow(2.0, -mw_f))
        persisted_rows.append((sl_can, _bare_from_qualified(ul, sl_can, str(ul_raw), is_ms=is_ms), ul, sr_can, _bare_from_qualified(ur, sr_can, str(ur_raw), is_ms=is_ms), ur, mw_f, mp_f))
        _record_pair_in_edges_by_uid(edges_by_uid, q_to_raw, ul, ul_cmp, ur, ur_cmp, mw_f, src_canon_map, is_ms=is_ms, within=within)


def _prepare_linker_settings(loaded: dict[str, Any] | None, union_cols: Mapping[str, tuple[str, str]], unscored: Sequence[dict[str, Any]], cfg: Mapping[str, Any] | None, *, is_ms: bool, n_ex: int, uid_col: str) -> dict[str, Any] | None:
    eff_lt = _resolve_incremental_link_type(loaded, cfg, is_ms=is_ms, n_tables=n_ex)
    if loaded is None:
        fb = _build_fallback_splink_settings(union_cols, unscored, link_type=eff_lt, uid_col=uid_col)
        return fb if fb["comparisons"] else None
    brs = list(loaded.get("blocking_rules_to_generate_predictions") or ()) or list((cfg or {}).get("blocking") or ())
    if not brs:
        col_set = set(union_cols)
        brs = [brl.block_on(cname) for clow, (cname, _) in union_cols.items() if not (clow.endswith("__clean") and clow.removesuffix("__clean") in col_set)][:5]
    return {**loaded, "link_type": eff_lt, "unique_id_column_name": uid_col, "blocking_rules_to_generate_predictions": brs}


def _run_splink_predict_calls(linker: Any, ex_views: Mapping[str, str], new_sdf: Any, n_unscored: int, threshold_weight: float) -> tuple[Any, Any]:
    ex_sdfs = list((getattr(linker, "_input_tables_dict", None) or {}).values()) if ex_views else []
    within_sdf: Any = None
    between_sdf: Any = None
    with _c.override_retain_columns(linker, retain_matching=False, retain_intermediate=False), _c.prior_only_prediction_guard(linker):
        if n_unscored >= 2:
            within_sdf = linker.inference.predict_within(new_sdf, threshold_match_weight=threshold_weight, warning_mode="never")
        if ex_sdfs:
            ex_arg: Any = ex_sdfs[0] if len(ex_sdfs) == 1 else ex_sdfs
            between_sdf = linker.inference.predict_between(ex_arg, new_sdf, threshold_match_weight=threshold_weight, warning_mode="never")
    return within_sdf, between_sdf


def _score_unscored_with_splink(
    con: duckdb.DuckDBPyConnection,
    unscored: Sequence[dict[str, Any]],
    ent_tbls: Sequence[str],
    edges_by_uid: dict[str, list[dict[str, Any]]],
    *,
    store: ProjectStore | None,
    cfg: Mapping[str, Any] | None,
    threshold_weight: float,
    model_version: str,
    is_ms: bool,
    uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    evaluated_raw_out: set[str] | None = None,
    keep_tf_tables: bool = False,
) -> list[tuple[str, str, str, str, str, str, float, float]]:
    persisted_rows: list[tuple[str, str, str, str, str, str, float, float]] = []
    if not unscored or (not ent_tbls and len(unscored) < 2):
        return persisted_rows
    tok = uuid.uuid4().hex[:8]
    loaded = _load_incremental_model_settings(store, cfg, model_version)
    uid_col = str((loaded or {}).get("unique_id_column_name") or "unique_id")
    temp_views, temp_tf_tbls, tf_sdfs, created_new_tbls, created_ex_tbls = list[str](), list[str](), list[Any](), list[str](), list[str]()
    raw_new_name: str | None = None
    linker: Any = None
    new_sdf: Any = None
    within_sdf: Any = None
    between_sdf: Any = None
    try:
        ex_views, union_cols, created_ex, created_ex_tbls = _build_existing_splink_views(con, store, ent_tbls, cfg, src_canon_map, is_ms=is_ms, uid_col=uid_col, tok=tok)
        temp_views.extend(created_ex)
        new_view, raw_new_name, q_to_raw, union_cols, created_new_tbls = _build_new_splink_view(
            con, unscored, union_cols, store=store, cfg=cfg, uid_col=uid_col, eff_uid_cols=uid_cols, src_uid_map=src_uid_map, src_canon_map=src_canon_map, is_ms=is_ms, tok=tok
        )
        temp_views.append(new_view)
        if (settings := _prepare_linker_settings(loaded, union_cols, unscored, cfg, is_ms=is_ms, n_ex=len(ex_views), uid_col=uid_col)) is None:
            return persisted_rows
        s_link_only = settings.get("link_type") == "link_only"
        temp_dir = store.temp_dir if (store is not None and not getattr(store, "in_memory", True)) else Path(tempfile.gettempdir())
        linker = create_splink_linker(con, ex_views or {"delta": new_view}, settings, temp_dir=temp_dir, validate_settings=False)
        _ensure_incremental_tf_lookups(con, linker, ex_views, tf_sdfs, temp_tf_tbls)
        new_sdf = linker._db_api.register(con.table(new_view), table_name=f"__splink__inc_new_{tok}", dataset_display_name="delta")
        within_sdf, between_sdf = _run_splink_predict_calls(linker, ex_views, new_sdf, len(unscored), threshold_weight)
        if evaluated_raw_out is not None:
            evaluated_raw_out.update(q_to_raw.values())
        def_src = next(iter(ex_views), "default")
        _record_scored_sdf_edges(
            con, between_sdf, uid_col=uid_col, is_ms=is_ms, is_link_only=s_link_only, src_canon_map=src_canon_map, q_to_raw=q_to_raw, edges_by_uid=edges_by_uid, within=False, persisted_rows=persisted_rows, default_src=def_src
        )
        _record_scored_sdf_edges(
            con, within_sdf, uid_col=uid_col, is_ms=is_ms, is_link_only=s_link_only, src_canon_map=src_canon_map, q_to_raw=q_to_raw, edges_by_uid=edges_by_uid, within=True, persisted_rows=persisted_rows, default_src="delta"
        )
    finally:
        _c.drop_sdfs(within_sdf, between_sdf, new_sdf, *tf_sdfs, force=True, evict_linker=linker)
        if linker is not None:
            _c.drop_sdfs(*(getattr(linker, "_input_tables_dict", None) or {}).values(), force=True, evict_linker=linker)
            _c.drop_created_tables(con, linker)
        drop_temp_views(con, temp_views)
        drop_tbls = (*created_new_tbls, *created_ex_tbls) if keep_tf_tables else (*temp_tf_tbls, *created_new_tbls, *created_ex_tbls)
        for t in drop_tbls:
            su.drop_rel(con, t)
        if raw_new_name is not None:
            with contextlib.suppress(Exception):
                con.unregister(raw_new_name)
    return persisted_rows


def _upsert_edge_link(edges_by_uid: dict[str, list[dict[str, Any]]], owner_uid: str, target_uid: str, mw_f: float, src_canon_map: Mapping[str, str], *, is_ms: bool, keep_max: bool = False) -> None:
    use_cmp = is_ms or bool(src_canon_map)
    t_cmp = _lower_pfx(target_uid, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else target_uid
    bucket = edges_by_uid.setdefault(owner_uid, [])
    for item in bucket:
        cur_t = str(item.get("target_uid") or "")
        if (_lower_pfx(cur_t, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else cur_t) == t_cmp:
            prev = float(raw_p) if (raw_p := item.get("match_weight")) is not None else mw_f
            item["match_weight"] = max(prev, mw_f) if keep_max else mw_f
            return
    bucket.append({"target_uid": target_uid, "match_weight": mw_f})


def _lookup_staged_overlay_edges(con: duckdb.DuckDBPyConnection, query_cmp: list[str], cmp_to_raw: Mapping[str, str], src_canon_map: Mapping[str, str], *, is_ms: bool, edges_by_uid: dict[str, list[dict[str, Any]]]) -> None:
    if not query_cmp or not _table_exists(con, "_fused_inc_edges_overlay"):
        return
    use_cmp = is_ms or bool(src_canon_map)
    ul_sql = "qual_uid_l" if is_ms else "unique_id_l"
    ur_sql = "qual_uid_r" if is_ms else "unique_id_r"
    ul_cmp = _normalize_uid_col_sql(ul_sql, src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else ul_sql
    ur_cmp = _normalize_uid_col_sql(ur_sql, src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else ur_sql
    cmp_set = set(query_cmp)
    q = f"SELECT {ul_sql}, {ur_sql}, {ul_cmp}, {ur_cmp}, COALESCE(match_weight, 0.0) FROM _fused_inc_edges_overlay WHERE {ul_cmp} IN (SELECT UNNEST(?::VARCHAR[])) OR {ur_cmp} IN (SELECT UNNEST(?::VARCHAR[]))"
    for ul, ur, ul_c, ur_c, mw in con.execute(q, [query_cmp, query_cmp]).fetchall():
        ul_s, ur_s, ul_cs, ur_cs, mw_f = str(ul), str(ur), str(ul_c), str(ur_c), float(mw or 0.0)
        if ul_cs in cmp_set:
            _upsert_edge_link(edges_by_uid, cmp_to_raw.get(ul_cs, ul_s), ur_s, mw_f, src_canon_map, is_ms=is_ms)
        if ur_cs in cmp_set:
            _upsert_edge_link(edges_by_uid, cmp_to_raw.get(ur_cs, ur_s), ul_s, mw_f, src_canon_map, is_ms=is_ms)


def _load_staged_rescored_cmp(con: duckdb.DuckDBPyConnection, src_canon_map: Mapping[str, str], *, is_ms: bool) -> set[str]:
    if not _table_exists(con, "_fused_inc_rescored_uids"):
        return set()
    col = "qual_uid" if (is_ms or src_canon_map) else "bare_uid"
    return {_uid_cmp_key(str(r[0]), is_ms=is_ms, src_canon_map=src_canon_map) for r in con.execute(f"SELECT {col} FROM _fused_inc_rescored_uids").fetchall() if r[0] is not None}


def _scored_edge_uid_exprs(edge_cols: AbstractSet[str], q_el: str, q_er: str, src_canon_map: Mapping[str, str], *, is_ms: bool) -> tuple[str, str, str, str]:
    if is_ms and {"source_dataset_l", "source_dataset_r"} <= edge_cols:
        return (
            _qualify_uid_sql(q_el, "source_dataset_l", src_canon_map),
            _qualify_uid_sql(q_er, "source_dataset_r", src_canon_map),
            _qualify_uid_sql(q_el, "source_dataset_l", src_canon_map, lower_pfx=True),
            _qualify_uid_sql(q_er, "source_dataset_r", src_canon_map, lower_pfx=True),
        )
    if is_ms or src_canon_map:
        return (
            _normalize_uid_col_sql(q_el, src_canon_map, is_ms=is_ms),
            _normalize_uid_col_sql(q_er, src_canon_map, is_ms=is_ms),
            _normalize_uid_col_sql(q_el, src_canon_map, lower_pfx=True, is_ms=is_ms),
            _normalize_uid_col_sql(q_er, src_canon_map, lower_pfx=True, is_ms=is_ms),
        )
    return f"CAST({q_el} AS VARCHAR)", f"CAST({q_er} AS VARCHAR)", f"CAST({q_el} AS VARCHAR)", f"CAST({q_er} AS VARCHAR)"


def _lookup_existing_scored_edges(
    con: duckdb.DuckDBPyConnection, existing_edges_table: str, query_cmp: list[str], cmp_to_raw: Mapping[str, str], eff_uid_cols: Sequence[str], src_canon_map: Mapping[str, str], *, is_ms: bool, edges_by_uid: dict[str, list[dict[str, Any]]]
) -> None:
    if _table_exists(con, existing_edges_table):
        edge_cols_raw = su.describe_cols(con, existing_edges_table)
        edge_cols = {c.lower() for c in edge_cols_raw}
        pref_uid = next((u for u in eff_uid_cols if f"{u.lower()}_l" in edge_cols and f"{u.lower()}_r" in edge_cols), None)
        el_col, er_col = su.resolve_pair_id_col(edge_cols_raw, "l", preferred_uid=pref_uid), su.resolve_pair_id_col(edge_cols_raw, "r", preferred_uid=pref_uid)
        if el_col and er_col:
            cmp_set = set(query_cmp)
            rescored_cmp = _load_staged_rescored_cmp(con, src_canon_map, is_ms=is_ms)
            ul_sql, ur_sql, ul_cmp, ur_cmp = _scored_edge_uid_exprs(edge_cols, su.escape_identifier(el_col), su.escape_identifier(er_col), src_canon_map, is_ms=is_ms)
            mw_sql = "COALESCE(match_weight, 0.0)" if "match_weight" in edge_cols else "0.0::DOUBLE"
            q = f"SELECT {ul_sql}, {ur_sql}, {ul_cmp}, {ur_cmp}, {mw_sql} FROM {su.escape_identifier(existing_edges_table)} WHERE {ul_cmp} IN (SELECT UNNEST(?::VARCHAR[])) OR {ur_cmp} IN (SELECT UNNEST(?::VARCHAR[]))"
            for ul, ur, ul_c, ur_c, mw in con.execute(q, [query_cmp, query_cmp]).fetchall():
                ul_s, ur_s, ul_cs, ur_cs, mw_f = str(ul), str(ur), str(ul_c), str(ur_c), float(mw if mw is not None else 0.0)
                if rescored_cmp and (ul_cs in rescored_cmp or ur_cs in rescored_cmp):
                    continue
                if ul_cs in cmp_set:
                    _upsert_edge_link(edges_by_uid, cmp_to_raw.get(ul_cs, ul_s), ur_s, mw_f, src_canon_map, is_ms=is_ms, keep_max=True)
                if ur_cs in cmp_set:
                    _upsert_edge_link(edges_by_uid, cmp_to_raw.get(ur_cs, ur_s), ul_s, mw_f, src_canon_map, is_ms=is_ms, keep_max=True)
    _lookup_staged_overlay_edges(con, query_cmp, cmp_to_raw, src_canon_map, is_ms=is_ms, edges_by_uid=edges_by_uid)


def _collect_explicit_rescored_links(
    new_records: Sequence[dict[str, Any]],
    eff_uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    scored_rows_out: list[tuple[str, str, str, str, str, str, float, float]] | None,
    rescored_uids_out: list[tuple[str, str]] | None,
) -> None:
    for r in new_records:
        if not isinstance(r.get("candidate_links"), list) or (u := _extract_uid(r, eff_uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is None:
            continue
        r_u = str(u)
        src_u, bare_u = _bridge_src_and_bare_uid(r_u, r, src_canon_map, is_ms=is_ms)
        q_u = _qualify_uid(r_u, _ci_get(r, "source_dataset"), is_ms, src_canon_map)
        if rescored_uids_out is not None:
            rescored_uids_out.append((q_u, bare_u))
        if scored_rows_out is None:
            continue
        for lnk in r.get("candidate_links") or ():
            if (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None or _uid_cmp_key(t_norm, is_ms=is_ms, src_canon_map=src_canon_map) == _uid_cmp_key(q_u, is_ms=is_ms, src_canon_map=src_canon_map):
                continue
            mw_f = float(lnk.get("match_weight") or 0.0)
            mp_f = 1.0 / (1.0 + math.pow(2.0, -mw_f))
            t_src = _strip_src_pfx(str(_ci_get(lnk, "target_source_dataset", "source_dataset") or (t_norm.split(":", 1)[0] if is_ms and ":" in t_norm else src_u)))
            t_can = src_canon_map.get(t_src.lower(), t_src)
            t_bare = _bare_from_qualified(t_norm, t_can, t_norm, is_ms=is_ms)
            scored_rows_out.append((src_u, bare_u, q_u, t_can, t_bare, t_norm, mw_f, mp_f))


def _find_missing_link_edges(
    con: duckdb.DuckDBPyConnection,
    existing_edges_table: str,
    new_records: Sequence[dict[str, Any]],
    *,
    store: ProjectStore | None = None,
    clusters_table: str = "clusters",
    threshold_weight: float = 0.0,
    model_version: str = "v0001",
    is_ms: bool = False,
    cfg: Mapping[str, Any] | None = None,
    uid_cols: Sequence[str] = (),
    force_rescore: bool = False,
    scored_rows_out: list[tuple[str, str, str, str, str, str, float, float]] | None = None,
    rescored_uids_out: list[tuple[str, str]] | None = None,
    keep_tf_tables: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    del clusters_table
    edges_by_uid: dict[str, list[dict[str, Any]]] = {}
    eff_cfg = cfg if cfg is not None else (store.read_config() if (store is not None and hasattr(store, "read_config")) else None)
    eff_uid_cols = tuple(uid_cols) if uid_cols else _configured_uid_cols(eff_cfg)
    src_uid_map, src_canon_map = _configured_source_uid_map(eff_cfg), _effective_source_canon_map(con, store, eff_cfg)
    if force_rescore:
        _collect_explicit_rescored_links(new_records, eff_uid_cols, src_uid_map, src_canon_map, is_ms=is_ms, scored_rows_out=scored_rows_out, rescored_uids_out=rescored_uids_out)
    key_pairs = [
        (u_s, _qualify_uid(u_s, _ci_get(r, "source_dataset"), is_ms, src_canon_map))
        for r in new_records
        if not isinstance(r.get("candidate_links"), list) and (u := _extract_uid(r, eff_uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is not None
        for u_s in (str(u),)
    ]
    if not key_pairs:
        return edges_by_uid
    use_cmp = is_ms or bool(src_canon_map)
    query_cmp = list(dict.fromkeys((_lower_pfx(q_u, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else q_u) for _, q_u in key_pairs))
    cmp_to_raw = {(_lower_pfx(q_u, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else q_u): r_u for r_u, q_u in key_pairs}
    if not force_rescore:
        _lookup_existing_scored_edges(con, existing_edges_table, query_cmp, cmp_to_raw, eff_uid_cols, src_canon_map, is_ms=is_ms, edges_by_uid=edges_by_uid)
    skip_cols = _META_RECORD_COLS | {u.lower() for u in eff_uid_cols}
    unscored = [
        r
        for r in new_records
        if not isinstance(r.get("candidate_links"), list)
        and (u := _extract_uid(r, eff_uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is not None
        and (force_rescore or str(u) not in edges_by_uid)
        and any(k.lower() not in skip_cols and v is not None and str(v).strip() != "" for k, v in r.items())
    ]
    evaluated_raw: set[str] = set()
    if unscored:
        ent_tbls = _discover_existing_entity_tables(con, store, eff_cfg)
        scored_rows = _score_unscored_with_splink(
            con,
            unscored,
            ent_tbls,
            edges_by_uid,
            store=store,
            cfg=eff_cfg,
            threshold_weight=float(threshold_weight),
            model_version=model_version,
            is_ms=is_ms,
            uid_cols=eff_uid_cols,
            src_uid_map=src_uid_map,
            src_canon_map=src_canon_map,
            evaluated_raw_out=evaluated_raw,
            keep_tf_tables=keep_tf_tables,
        )
        if scored_rows_out is not None:
            scored_rows_out.extend(scored_rows)
        if force_rescore and rescored_uids_out is not None and evaluated_raw:
            rescored_uids_out.extend((q_u, _bare_from_qualified(q_u, "", r_u, is_ms=False) if not is_ms else (q_u.split(":", 1)[1] if ":" in q_u else r_u)) for r_u, q_u in key_pairs if r_u in evaluated_raw)
    if force_rescore and (missing_cmp := [c for c, raw_u in cmp_to_raw.items() if raw_u not in edges_by_uid and raw_u not in evaluated_raw]):
        _lookup_existing_scored_edges(con, existing_edges_table, missing_cmp, cmp_to_raw, eff_uid_cols, src_canon_map, is_ms=is_ms, edges_by_uid=edges_by_uid)
    return edges_by_uid


def _fetch_existing_clusters_for_targets(
    con: duckdb.DuckDBPyConnection,
    clusters_table: str,
    new_records: Sequence[dict[str, Any]],
    edges_by_uid: dict[str, list[dict[str, Any]]],
    *,
    is_ms: bool = False,
    source_canon_map: Mapping[str, str] | None = None,
    uid_cols: Sequence[str] = (),
    source_uid_map: Mapping[str, str] | None = None,
    pending_bridge_uids: AbstractSet[str] = frozenset(),
) -> dict[str, str]:
    raw_targets = {str(lnk["target_uid"]) for r in new_records for lnk in r.get("candidate_links", []) if lnk.get("target_uid") is not None} | {
        str(e["target_uid"]) for es in edges_by_uid.values() for e in es if e.get("target_uid") is not None
    }
    use_cmp = is_ms or bool(source_canon_map)
    batch_cmp = {
        (_lower_pfx(q_u, is_ms=is_ms, source_canon_map=source_canon_map) if use_cmp else q_u)
        for r in new_records
        if (u := _extract_uid(r, uid_cols, source_uid_map=source_uid_map, source_canon_map=source_canon_map)) is not None
        for q_u in (_qualify_uid(str(u), _ci_get(r, "source_dataset"), is_ms, source_canon_map),)
    }
    if pending_bridge_uids:
        batch_cmp |= {(_lower_pfx(u, is_ms=is_ms, source_canon_map=source_canon_map) if use_cmp else u) for u in pending_bridge_uids}
    norm_targets = [_qualify_uid(t, None, True, source_canon_map) if use_cmp else t for t in raw_targets]
    cmp_to_norm = {k: nt for nt in norm_targets if (k := (_lower_pfx(nt, is_ms=is_ms, source_canon_map=source_canon_map) if use_cmp else nt)) not in batch_cmp}
    if cmp_to_norm and _table_exists(con, clusters_table):
        cl_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
        uid_cmp_sql = _clusters_uid_sql(cl_cols, is_ms=is_ms, source_canon_map=source_canon_map, lower_pfx=use_cmp)
        q = f"SELECT {uid_cmp_sql}, CAST(cluster_id AS VARCHAR) FROM {su.escape_identifier(clusters_table)} WHERE {uid_cmp_sql} IN (SELECT UNNEST(?::VARCHAR[]))"
        return {cmp_to_norm.get(str(r[0]), str(r[0])): str(r[1]) for r in con.execute(q, [list(cmp_to_norm)]).fetchall()}
    return {}


def _parse_bridge_candidates(raw: Sequence[Any] | None) -> tuple[list[str], dict[str, float]]:
    cids: list[str] = []
    weights: dict[str, float] = {}
    seen: set[str] = set()
    for item in raw or ():
        cid = str(item.get("id", "")).strip() if isinstance(item, Mapping) else str(item).strip()
        if not cid:
            continue
        if cid not in seen:
            seen.add(cid)
            cids.append(cid)
        if isinstance(item, Mapping) and isinstance(w := item.get("weight"), (int, float)) and not isinstance(w, bool) and math.isfinite(float(w)):
            weights[cid] = round(float(w), 4)
    return cids, weights


def _serialize_bridge_candidates(bridge: Mapping[str, Any]) -> list[Any]:
    raw_cands = bridge.get("candidate_cluster_ids") or ()
    mw = bridge.get("match_weights")
    if not isinstance(mw, Mapping) or not mw:
        return list(raw_cands)
    out: list[Any] = []
    for item in raw_cands:
        if isinstance(item, Mapping):
            out.append(dict(item))
        elif (cid := str(item)) in mw:
            out.append({"id": cid, "weight": round(float(mw[cid]), 4)})
        else:
            out.append(cid)
    return out


def _persist_bridge_resolutions(store: ProjectStore, bridges_created: list[dict[str, Any]], record_count: int, *, job_id: str | None = None, model_version: str = "v0001") -> tuple[list[str], str | None]:
    created_ids: list[str] = []
    created_job: list[str] = []
    if bridges_created and hasattr(store, "uow"):
        canon_mv = canonical_model_version_id(model_version)

        @retriable_uow()
        def _save_bridges() -> None:
            created_ids.clear()
            created_job.clear()
            with store.uow() as session:
                inc_jid = job_id or f"inc_{uuid.uuid4().hex[:12]}"
                if not job_id:
                    session.add(Job(id=inc_jid, kind="match_incremental", params_json={"record_count": record_count, "model_version": canon_mv}, status="done", progress=1.0))
                    session.flush()
                    created_job.append(inc_jid)
                elif (ex_job := session.get(Job, job_id)) is not None:
                    ex_job.params_json = {**(ex_job.params_json or {}), "model_version": canon_mv}
                    session.add(ex_job)
                for b in bridges_created:
                    row = BridgeResolution(incremental_job_id=inc_jid, uid=b["uid"], src=b["src"], candidate_cluster_ids_json=_serialize_bridge_candidates(b), status="pending")
                    session.add(row)
                    session.flush()
                    created_ids.append(str(row.id))

        _save_bridges()
    return created_ids, (created_job[0] if created_job else None)


def _resolve_active_model_version(store: ProjectStore | None) -> str | None:
    if store is not None and hasattr(store, "get_sqlite_session"):
        with contextlib.suppress(Exception), store.get_sqlite_session() as sess:
            if (mv := sess.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True)))) is not None:
                return str(mv.version)
    if store is not None and hasattr(store, "read_config"):
        with contextlib.suppress(Exception):
            if raw := str((store.read_config() or {}).get("active_model_version") or "").strip():
                return raw
    return None


def _should_mount_active_clusters(store: ProjectStore | None, clusters_table: str, model_version: str | None = None) -> bool:
    if clusters_table == "clusters":
        return True
    if (active_ver := _resolve_active_model_version(store)) is None:
        return True
    target_ver = model_version or clusters_table.removeprefix("clusters_")
    return canonical_model_version_id(target_ver) == canonical_model_version_id(active_ver)


def _init_inc_base(con: duckdb.DuckDBPyConnection, clusters_table: str, *, is_ms: bool, source_canon_map: Mapping[str, str] | None, update_active: bool) -> bool:
    if _table_exists(con, "_fused_inc_base"):
        return True
    v_row = con.execute("SELECT sql FROM duckdb_views() WHERE schema_name = 'main' AND view_name = ?", [clusters_table]).fetchone()
    if v_row and v_row[0]:
        if m := re.search(r"\bAS\b\s*", v_sql := str(v_row[0]).strip().rstrip(";"), re.IGNORECASE):
            select_sql = " ".join(v_sql[m.end() :].strip().split())
            v_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
            su.drop_rel(con, "_fused_inc_base")
            if "source_dataset" in v_cols or "unique_id" in v_cols:
                con.execute(f"CREATE TABLE _fused_inc_base AS\nSELECT CAST(cluster_id AS VARCHAR) AS cluster_id, {_clusters_uid_sql(v_cols, is_ms=is_ms, source_canon_map=source_canon_map)} AS unique_id FROM ({select_sql}) _b")
            else:
                con.execute(f"CREATE TABLE _fused_inc_base AS\n{select_sql}")
            return True
    elif (t_row := con.execute("SELECT COUNT(*) FROM duckdb_tables() WHERE schema_name = 'main' AND table_name = ?", [clusters_table]).fetchone()) and int(t_row[0]) > 0:
        if clusters_table != "clusters" and update_active:
            su.drop_rel(con, "clusters")
        t_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
        con.execute(f"ALTER TABLE {su.escape_identifier(clusters_table)} RENAME TO _fused_inc_base_tbl")
        con.execute(f"CREATE OR REPLACE VIEW _fused_inc_base AS\nSELECT CAST(cluster_id AS VARCHAR) AS cluster_id, {_clusters_uid_sql(t_cols, is_ms=is_ms, source_canon_map=source_canon_map)} AS unique_id\nFROM _fused_inc_base_tbl")
        return True
    return False


def _stage_incremental_overlay(con: duckdb.DuckDBPyConnection, new_clusters_assigned: list[dict[str, Any]], clusters_table: str, *, is_ms: bool = False, source_canon_map: Mapping[str, str] | None = None, update_active: bool = True) -> str:
    has_base = _init_inc_base(con, clusters_table, is_ms=is_ms, source_canon_map=source_canon_map, update_active=update_active)
    con.execute("CREATE TABLE IF NOT EXISTS _fused_inc_overlay (cluster_id VARCHAR, unique_id VARCHAR)")
    use_cmp = is_ms or bool(source_canon_map)
    if new_clusters_assigned:
        by_uid = (
            dict({_lower_pfx(str(a["unique_id"]), is_ms=is_ms, source_canon_map=source_canon_map): (str(a["unique_id"]), str(a["cluster_id"])) for a in new_clusters_assigned}.values())
            if use_cmp
            else {str(a["unique_id"]): str(a["cluster_id"]) for a in new_clusters_assigned}
        )
        _register_arrow_temp_table(con, "_fused_inc_new_assigned", {"unique_id": list(by_uid.keys()), "cluster_id": list(by_uid.values())}, pa.schema([("unique_id", pa.string()), ("cluster_id", pa.string())]))
        del_cond = (
            f"{_normalize_uid_col_sql('_fused_inc_overlay.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)} = {_normalize_uid_col_sql('b.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)}"
            if use_cmp
            else "_fused_inc_overlay.unique_id = b.unique_id"
        )
        try:
            con.execute(f"DELETE FROM _fused_inc_overlay USING _fused_inc_new_assigned b WHERE {del_cond}; INSERT INTO _fused_inc_overlay SELECT cluster_id, unique_id FROM _fused_inc_new_assigned;")
        finally:
            su.drop_rel(con, "_fused_inc_new_assigned")
    anti_cond = (
        f"{_normalize_uid_col_sql('b.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)} = {_normalize_uid_col_sql('o.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)}"
        if use_cmp
        else "CAST(b.unique_id AS VARCHAR) = o.unique_id"
    )
    return (
        f"SELECT cluster_id, unique_id FROM _fused_inc_overlay\nUNION ALL\nSELECT CAST(b.cluster_id AS VARCHAR) AS cluster_id, CAST(b.unique_id AS VARCHAR) AS unique_id\nFROM _fused_inc_base b\nANTI JOIN _fused_inc_overlay o ON {anti_cond}"
        if has_base
        else "SELECT cluster_id, unique_id FROM _fused_inc_overlay"
    )


_EDGE_OVERLAY_SCHEMA = pa.schema(
    [
        ("source_dataset_l", pa.string()),
        ("unique_id_l", pa.string()),
        ("qual_uid_l", pa.string()),
        ("source_dataset_r", pa.string()),
        ("unique_id_r", pa.string()),
        ("qual_uid_r", pa.string()),
        ("match_weight", pa.float64()),
        ("match_probability", pa.float64()),
    ]
)


_RESCORED_UIDS_SCHEMA = pa.schema([("qual_uid", pa.string()), ("bare_uid", pa.string())])


def _stage_rescored_uids(con: duckdb.DuckDBPyConnection, rescored_pairs: Sequence[tuple[str, str]], src_canon_map: Mapping[str, str], *, is_ms: bool) -> None:
    if not rescored_pairs:
        return
    con.execute("CREATE TABLE IF NOT EXISTS _fused_inc_rescored_uids (qual_uid VARCHAR, bare_uid VARCHAR)")
    use_cmp = is_ms or bool(src_canon_map)
    dedup = {(_lower_pfx(q_u, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else q_u): (q_u, b_u) for q_u, b_u in rescored_pairs}
    vals = list(dedup.values())
    _register_arrow_temp_table(con, "_fused_inc_rescored_batch", {"qual_uid": [v[0] for v in vals], "bare_uid": [v[1] for v in vals]}, _RESCORED_UIDS_SCHEMA)
    try:
        r_cmp = _normalize_uid_col_sql("_fused_inc_rescored_uids.qual_uid", src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else "_fused_inc_rescored_uids.qual_uid"
        b_cmp = _normalize_uid_col_sql("b.qual_uid", src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else "b.qual_uid"
        con.execute(f"DELETE FROM _fused_inc_rescored_uids USING _fused_inc_rescored_batch b WHERE {r_cmp} = {b_cmp}; INSERT INTO _fused_inc_rescored_uids SELECT qual_uid, bare_uid FROM _fused_inc_rescored_batch;")
        if _table_exists(con, "_fused_inc_edges_overlay"):
            ol_cmp = _normalize_uid_col_sql("_fused_inc_edges_overlay.qual_uid_l", src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else "_fused_inc_edges_overlay.unique_id_l"
            or_cmp = _normalize_uid_col_sql("_fused_inc_edges_overlay.qual_uid_r", src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else "_fused_inc_edges_overlay.unique_id_r"
            con.execute(f"DELETE FROM _fused_inc_edges_overlay USING _fused_inc_rescored_batch b WHERE {ol_cmp} = {b_cmp} OR {or_cmp} = {b_cmp}")
    finally:
        su.drop_rel(con, "_fused_inc_rescored_batch")


def _stage_incremental_edges_overlay(con: duckdb.DuckDBPyConnection, rows: Sequence[tuple[str, str, str, str, str, str, float, float]]) -> None:
    if not rows:
        return
    con.execute(
        "CREATE TABLE IF NOT EXISTS _fused_inc_edges_overlay "
        "(source_dataset_l VARCHAR, unique_id_l VARCHAR, qual_uid_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, qual_uid_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
    )
    dedup: dict[tuple[str, str], tuple[str, str, str, str, str, str, float, float]] = {}
    for r in rows:
        k = (r[2].lower(), r[5].lower()) if r[2].lower() <= r[5].lower() else (r[5].lower(), r[2].lower())
        if k not in dedup or r[6] >= dedup[k][6]:
            dedup[k] = r
    vals = list(dedup.values())
    cols = [f.name for f in _EDGE_OVERLAY_SCHEMA]
    _register_arrow_temp_table(con, "_fused_inc_edges_batch", {c: [v[i] for v in vals] for i, c in enumerate(cols)}, _EDGE_OVERLAY_SCHEMA)
    try:
        con.execute(
            "DELETE FROM _fused_inc_edges_overlay USING _fused_inc_edges_batch b "
            "WHERE LEAST(LOWER(_fused_inc_edges_overlay.qual_uid_l), LOWER(_fused_inc_edges_overlay.qual_uid_r)) = LEAST(LOWER(b.qual_uid_l), LOWER(b.qual_uid_r)) "
            "AND GREATEST(LOWER(_fused_inc_edges_overlay.qual_uid_l), LOWER(_fused_inc_edges_overlay.qual_uid_r)) = GREATEST(LOWER(b.qual_uid_l), LOWER(b.qual_uid_r)); "
            f"INSERT INTO _fused_inc_edges_overlay SELECT {', '.join(cols)} FROM _fused_inc_edges_batch;"
        )
    finally:
        su.drop_rel(con, "_fused_inc_edges_batch")


_FIXED_EDGE_COL_SQL: dict[str, str] = {
    "source_dataset_l": "o.source_dataset_l",
    "source_dataset_r": "o.source_dataset_r",
    "match_weight": "o.match_weight",
    "match_probability": "o.match_probability",
    "probability": "o.match_probability",
    "match_key": "'0'::VARCHAR",
    "pair_id": "hash(o.source_dataset_l, o.unique_id_l, o.source_dataset_r, o.unique_id_r)::UBIGINT",
}


def _edge_id_sql_type(ctype: str, *, allow_int_uid: bool) -> str:
    return ctype if (allow_int_uid or "INT" not in ctype.strip().upper()) else "VARCHAR"


def _edge_overlay_col_expr(cname: str, ctype: str, *, is_ms: bool, has_src_cols: bool, allow_int_uid: bool) -> str:
    col_l, qc = cname.lower(), su.escape_identifier(cname)
    if fixed := _FIXED_EDGE_COL_SQL.get(col_l):
        return f"{fixed} AS {qc}"
    uid_l = "o.unique_id_l" if (not is_ms or has_src_cols) else "o.qual_uid_l"
    uid_r = "o.unique_id_r" if (not is_ms or has_src_cols) else "o.qual_uid_r"
    id_type = _edge_id_sql_type(ctype, allow_int_uid=allow_int_uid)
    if col_l == "join_key_l":
        return f"TRY_CAST({"o.source_dataset_l || '-__-' || o.unique_id_l" if is_ms else uid_l} AS {id_type}) AS {qc}"
    if col_l == "join_key_r":
        return f"TRY_CAST({"o.source_dataset_r || '-__-' || o.unique_id_r" if is_ms else uid_r} AS {id_type}) AS {qc}"
    if col_l.endswith("_l"):
        return f"TRY_CAST({uid_l} AS {id_type}) AS {qc}"
    if col_l.endswith("_r"):
        return f"TRY_CAST({uid_r} AS {id_type}) AS {qc}"
    return f"NULL::{ctype} AS {qc}"


def _overlay_allows_bigint_uids(con: duckdb.DuckDBPyConnection) -> bool:
    row = con.execute("SELECT 1 FROM _fused_inc_edges_overlay WHERE TRY_CAST(unique_id_l AS BIGINT) IS NULL OR TRY_CAST(unique_id_r AS BIGINT) IS NULL LIMIT 1").fetchone()
    return row is None


def _edge_table_endpoint_cmp_sql(alias: str, q_col: str, side: str, src_canon_map: Mapping[str, str], *, is_ms: bool, has_src: bool) -> str:
    col_ref = f"{alias}.{q_col}"
    if is_ms and has_src:
        return _qualify_uid_sql(col_ref, f"{alias}.source_dataset_{side}", src_canon_map, lower_pfx=True, is_ms=True)
    if is_ms or src_canon_map:
        return _normalize_uid_col_sql(col_ref, src_canon_map, lower_pfx=True, is_ms=is_ms)
    return f"CAST({col_ref} AS VARCHAR)"


def _edge_pair_match_cond(alias: str, q_el: str, q_er: str, src_canon_map: Mapping[str, str], *, is_ms: bool, has_src: bool) -> str:
    t_ul = _edge_table_endpoint_cmp_sql(alias, q_el, "l", src_canon_map, is_ms=is_ms, has_src=has_src)
    t_ur = _edge_table_endpoint_cmp_sql(alias, q_er, "r", src_canon_map, is_ms=is_ms, has_src=has_src)
    use_cmp = is_ms or bool(src_canon_map)
    o_ul = _normalize_uid_col_sql("o.qual_uid_l", src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else "o.unique_id_l"
    o_ur = _normalize_uid_col_sql("o.qual_uid_r", src_canon_map, lower_pfx=True, is_ms=is_ms) if use_cmp else "o.unique_id_r"
    return f"LEAST({t_ul}, {t_ur}) = LEAST({o_ul}, {o_ur}) AND GREATEST({t_ul}, {t_ur}) = GREATEST({o_ul}, {o_ur})"


def _edge_rescored_match_cond(alias: str, q_el: str, q_er: str, src_canon_map: Mapping[str, str], *, is_ms: bool, has_src: bool) -> str:
    t_ul = _edge_table_endpoint_cmp_sql(alias, q_el, "l", src_canon_map, is_ms=is_ms, has_src=has_src)
    t_ur = _edge_table_endpoint_cmp_sql(alias, q_er, "r", src_canon_map, is_ms=is_ms, has_src=has_src)
    r_u = _normalize_uid_col_sql("r.qual_uid", src_canon_map, lower_pfx=True, is_ms=is_ms) if (is_ms or src_canon_map) else "r.bare_uid"
    return f"{t_ul} = {r_u} OR {t_ur} = {r_u}"


def _append_edges_to_physical_table(con: duckdb.DuckDBPyConnection, tbl: str, src_canon_map: Mapping[str, str], *, is_ms: bool, has_overlay: bool, has_rescored: bool) -> None:
    desc = [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE {su.escape_identifier(tbl)}").fetchall()]
    col_low = {c.lower() for c, _ in desc}
    has_src = {"source_dataset_l", "source_dataset_r"} <= col_low
    el = su.resolve_pair_id_col([c for c, _ in desc], "l")
    er = su.resolve_pair_id_col([c for c, _ in desc], "r")
    if not el or not er:
        return
    q_tbl, q_el, q_er = su.escape_identifier(tbl), su.escape_identifier(el), su.escape_identifier(er)
    if has_rescored:
        r_cond = _edge_rescored_match_cond(q_tbl, q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)
        con.execute(f"DELETE FROM {q_tbl} USING _fused_inc_rescored_uids r WHERE {r_cond}")
    if not has_overlay:
        return
    allow_int = _overlay_allows_bigint_uids(con)
    projs = ", ".join(_edge_overlay_col_expr(c, ct, is_ms=is_ms, has_src_cols=has_src, allow_int_uid=allow_int) for c, ct in desc)
    pair_cond = _edge_pair_match_cond(q_tbl, q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)
    con.execute(f"DELETE FROM {q_tbl} USING _fused_inc_edges_overlay o WHERE {pair_cond}; INSERT INTO {q_tbl} SELECT {projs} FROM _fused_inc_edges_overlay o;")


def _find_version_scored_dir(store: ProjectStore, model_version: str, cfg: Mapping[str, Any] | None) -> Path:
    pdir = store.pairs_dir
    ah = str((cfg or {}).get("active_blocking_hash") or "").strip()
    v_tags = set(_model_version_variants(model_version))
    if pdir.is_dir():
        candidates = [vd for b in _scored_bases(pdir, ah or None) for vd in b.iterdir() if vd.is_dir() and vd.name in v_tags]
        if candidates:
            return max(candidates, key=lambda d: (_ver_key(d), str(d)))
    return pdir / (ah or "incremental") / "scored" / canonical_model_version_id(model_version)


def _mount_version_scored_views(con: duckdb.DuckDBPyConnection, store: ProjectStore, vd: Path, *, update_active: bool) -> None:
    raw_con = getattr(con, "_raw", con)
    v_rel = f"scored_{vd.name}"
    all_pqs = [f for f in sorted(vd.glob("*.parquet")) if su.is_valid_parquet(f)]
    if not all_pqs:
        su.drop_rel(raw_con, v_rel)
        return
    v_sql = f"SELECT * FROM read_parquet([{', '.join(su.sql_str(p.resolve()) for p in all_pqs)}], union_by_name=true)"
    su.drop_rel(raw_con, v_rel)
    raw_con.execute(f"CREATE OR REPLACE VIEW {su.escape_identifier(v_rel)} AS {v_sql}")
    if update_active:
        su.drop_rel(raw_con, "scored_pairs")
        raw_con.execute(f'CREATE OR REPLACE VIEW "scored_pairs" AS {v_sql}')
        if hasattr(store, "set_table_count"):
            store.set_table_count("scored_pairs", sum(pq.read_metadata(f).num_rows for f in all_pqs))


@dataclass
class _PersistBackupState:
    tok: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    parquet_backups: list[tuple[Path, Path | None]] = field(default_factory=list)
    scored_dir: Path | None = None
    inmem_cl_snap: str | None = None
    created_bridge_ids: list[str] = field(default_factory=list)
    created_job_id: str | None = None

    def stage_parquet(self, target_pq: Path) -> None:
        if any(t == target_pq for t, _ in self.parquet_backups):
            return
        if target_pq.is_file():
            bak_pq = target_pq.with_name(f".{target_pq.name}.{self.tok}.bak")
            shutil.copyfile(target_pq, bak_pq)
            self.parquet_backups.append((target_pq, bak_pq))
        else:
            self.parquet_backups.append((target_pq, None))


def _prune_touched_scored_parquet(con: duckdb.DuckDBPyConnection, pq_path: Path, src_canon_map: Mapping[str, str], *, is_ms: bool, has_overlay: bool, has_rescored: bool, backup: _PersistBackupState | None = None) -> bool:
    pq_sql = su.sql_str(pq_path.resolve())
    col_names = [str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({pq_sql})").fetchall()]
    q_el = su.escape_identifier(su.resolve_pair_id_col(col_names, "l") or "unique_id_l")
    q_er = su.escape_identifier(su.resolve_pair_id_col(col_names, "r") or "unique_id_r")
    has_src = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c in col_names}
    checks = [
        *(f"EXISTS (SELECT 1 FROM _fused_inc_rescored_uids r WHERE {_edge_rescored_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)})" for _ in (1,) if has_rescored),
        *(f"EXISTS (SELECT 1 FROM _fused_inc_edges_overlay o WHERE {_edge_pair_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)})" for _ in (1,) if has_overlay),
    ]
    if not checks or con.execute(f"SELECT 1 FROM read_parquet({pq_sql}) p WHERE {' OR '.join(checks)} LIMIT 1").fetchone() is None:
        return False
    p_cols = ", ".join(f"p.{su.escape_identifier(c)}" for c in col_names)
    base_q = f"SELECT {p_cols} FROM read_parquet({pq_sql}) p"
    if has_rescored:
        base_q = f"{base_q} ANTI JOIN _fused_inc_rescored_uids r ON {_edge_rescored_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"
    if has_overlay:
        base_q = f"SELECT {p_cols} FROM ({base_q}) p ANTI JOIN _fused_inc_edges_overlay o ON {_edge_pair_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"
    tmp = "_fused_inc_sib_prune"
    try:
        con.execute(f"CREATE OR REPLACE TEMP TABLE {tmp} AS {base_q}")
        if backup is not None:
            backup.stage_parquet(pq_path)
        su.copy_parquet_atomic(con, f"SELECT {', '.join(su.escape_identifier(c) for c in col_names)} FROM {tmp}", pq_path)
    finally:
        su.drop_rel(con, tmp)
    return True


def _default_inc_edge_desc(con: duckdb.DuckDBPyConnection, siblings: Sequence[Path], inc_pq: Path, *, had_inc: bool) -> list[tuple[str, str]]:
    if siblings:
        return [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({su.sql_str(siblings[0].resolve())})").fetchall()]
    if had_inc:
        return [(str(r[0]), str(r[1])) for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({su.sql_str(inc_pq.resolve())})").fetchall()]
    return [
        ("unique_id_l", "VARCHAR"),
        ("unique_id_r", "VARCHAR"),
        ("source_dataset_l", "VARCHAR"),
        ("source_dataset_r", "VARCHAR"),
        ("match_weight", "DOUBLE"),
        ("match_probability", "DOUBLE"),
        ("match_key", "VARCHAR"),
        ("pair_id", "UBIGINT"),
    ]


def _write_merged_inc_edges_file(
    con: duckdb.DuckDBPyConnection, inc_pq: Path, siblings: Sequence[Path], src_canon_map: Mapping[str, str], *, is_ms: bool, has_overlay: bool, has_rescored: bool, had_inc: bool, backup: _PersistBackupState | None = None
) -> None:
    desc = _default_inc_edge_desc(con, siblings, inc_pq, had_inc=had_inc)
    has_src = {"source_dataset_l", "source_dataset_r"} <= {c.lower() for c, _ in desc}
    allow_int = _overlay_allows_bigint_uids(con) if has_overlay else True
    projs = ", ".join(_edge_overlay_col_expr(c, ct, is_ms=is_ms, has_src_cols=has_src, allow_int_uid=allow_int) for c, ct in desc)
    overlay_sql = f"SELECT {projs} FROM _fused_inc_edges_overlay o"
    prev_tmp = "_fused_inc_prev_edges"
    try:
        if had_inc:
            q_el = su.escape_identifier(su.resolve_pair_id_col([c for c, _ in desc], "l") or "unique_id_l")
            q_er = su.escape_identifier(su.resolve_pair_id_col([c for c, _ in desc], "r") or "unique_id_r")
            p_cols = ", ".join(f"p.{su.escape_identifier(c)}" for c, _ in desc)
            base_q = f"SELECT {p_cols} FROM read_parquet({su.sql_str(inc_pq.resolve())}) p"
            if has_rescored:
                base_q = f"{base_q} ANTI JOIN _fused_inc_rescored_uids r ON {_edge_rescored_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"
            if has_overlay:
                base_q = f"SELECT {p_cols} FROM ({base_q}) p ANTI JOIN _fused_inc_edges_overlay o ON {_edge_pair_match_cond('p', q_el, q_er, src_canon_map, is_ms=is_ms, has_src=has_src)}"
            con.execute(f"CREATE OR REPLACE TEMP TABLE {prev_tmp} AS {base_q}")
            new_sql = f"SELECT {', '.join(su.escape_identifier(c) for c, _ in desc)} FROM {prev_tmp}"
            if has_overlay:
                new_sql = f"{new_sql} UNION ALL BY NAME {overlay_sql}"
        else:
            new_sql = overlay_sql
        if backup is not None:
            backup.stage_parquet(inc_pq)
        su.copy_parquet_atomic(con, new_sql, inc_pq)
    finally:
        su.drop_rel(con, prev_tmp)


def _write_incremental_edges_parquet(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    model_version: str,
    cfg: Mapping[str, Any] | None,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    update_active: bool,
    has_overlay: bool,
    has_rescored: bool,
    backup: _PersistBackupState | None = None,
) -> None:
    vd = _find_version_scored_dir(store, model_version, cfg)
    inc_pq = vd / "incremental_edges.parquet"
    had_inc = inc_pq.is_file() and su.is_valid_parquet(inc_pq)
    siblings = [f for f in sorted(vd.glob("*.parquet")) if f.name != "incremental_edges.parquet" and su.is_valid_parquet(f)] if vd.is_dir() else []
    if not has_overlay and not had_inc and not (has_rescored and siblings):
        return
    vd.mkdir(parents=True, exist_ok=True)
    if backup is not None:
        backup.scored_dir = vd
    pruned = [_prune_touched_scored_parquet(con, sib, src_canon_map, is_ms=is_ms, has_overlay=has_overlay, has_rescored=has_rescored, backup=backup) for sib in siblings]
    if has_overlay or had_inc:
        _write_merged_inc_edges_file(con, inc_pq, siblings, src_canon_map, is_ms=is_ms, has_overlay=has_overlay, has_rescored=has_rescored, had_inc=had_inc, backup=backup)
    if has_overlay or had_inc or any(pruned):
        _mount_version_scored_views(con, store, vd, update_active=update_active)


def _persist_inmem_scored_edges(con: duckdb.DuckDBPyConnection, model_version: str, src_canon_map: Mapping[str, str], *, is_ms: bool, update_active: bool, has_overlay: bool, has_rescored: bool) -> None:
    target_tbl = f"scored_{canonical_model_version_id(model_version)}"
    if not _table_exists(con, target_tbl):
        if not has_overlay:
            return
        con.execute(f"CREATE TABLE {su.escape_identifier(target_tbl)} (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)")
    _append_edges_to_physical_table(con, target_tbl, src_canon_map, is_ms=is_ms, has_overlay=has_overlay, has_rescored=has_rescored)
    if update_active and not _table_exists(con, "scored_pairs"):
        con.execute(f'CREATE OR REPLACE VIEW "scored_pairs" AS {su.project_select_sql(con, target_tbl)}')


def _nonempty_temp_table(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    if not _table_exists(con, name):
        return False
    row = con.execute(f"SELECT 1 FROM {su.escape_identifier(name)} LIMIT 1").fetchone()
    return row is not None


def _persist_incremental_scored_edges(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    existing_edges_table: str,
    model_version: str,
    cfg: Mapping[str, Any] | None,
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    update_active: bool,
    backup: _PersistBackupState | None = None,
) -> None:
    has_overlay = _nonempty_temp_table(con, "_fused_inc_edges_overlay")
    has_rescored = _nonempty_temp_table(con, "_fused_inc_rescored_uids")
    if not has_overlay and not has_rescored:
        su.drop_rel(con, "_fused_inc_edges_overlay")
        su.drop_rel(con, "_fused_inc_rescored_uids")
        return
    try:
        phys_tables = {str(r[0]) for r in con.execute("SELECT table_name FROM duckdb_tables() WHERE schema_name = 'main'").fetchall()}
        ver_cands = [f"scored_{v}" for v in _model_version_variants(model_version)]
        phys_targets = [t for t in dict.fromkeys([*ver_cands, *((existing_edges_table,) if update_active else ())]) if t in phys_tables]
        if phys_targets:
            for pt in phys_targets:
                _append_edges_to_physical_table(con, pt, src_canon_map, is_ms=is_ms, has_overlay=has_overlay, has_rescored=has_rescored)
            return
        if existing_edges_table != "scored_pairs":
            return
        if not getattr(store, "in_memory", True) and hasattr(store, "pairs_dir"):
            _write_incremental_edges_parquet(con, store, model_version, cfg, src_canon_map, is_ms=is_ms, update_active=update_active, has_overlay=has_overlay, has_rescored=has_rescored, backup=backup)
            return
        _persist_inmem_scored_edges(con, model_version, src_canon_map, is_ms=is_ms, update_active=update_active, has_overlay=has_overlay, has_rescored=has_rescored)
    finally:
        su.drop_rel(con, "_fused_inc_edges_overlay")
        su.drop_rel(con, "_fused_inc_rescored_uids")


def _drop_inc_tf_tables(con: duckdb.DuckDBPyConnection) -> None:
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    with contextlib.suppress(Exception):
        for (tbl,) in raw_con.execute("SELECT table_name FROM duckdb_tables() WHERE STARTS_WITH(table_name, '_fused_inc_tf_')").fetchall():
            su.drop_rel(raw_con, str(tbl))


def _drop_cluster_staging_rels(con: duckdb.DuckDBPyConnection) -> None:
    for obj in ("_fused_inc_new_assigned", "_fused_inc_base", "_fused_inc_base_tbl", "_fused_inc_overlay"):
        su.drop_rel(con, obj)


def _drop_incremental_staging_rels(con: duckdb.DuckDBPyConnection) -> None:
    _drop_cluster_staging_rels(con)
    for obj in ("_fused_inc_edges_batch", "_fused_inc_edges_overlay", "_fused_inc_rescored_batch", "_fused_inc_rescored_uids", "_fused_inc_bridge_uids", "_fused_inc_new_cids"):
        su.drop_rel(con, obj)
    _drop_inc_tf_tables(con)


def _restore_base_tbl(con: duckdb.DuckDBPyConnection, clusters_table: str, *, update_active: bool = True) -> bool:
    bt = con.execute("SELECT COUNT(*) FROM duckdb_tables() WHERE schema_name = 'main' AND table_name = '_fused_inc_base_tbl'").fetchone()
    if not (bt and int(bt[0]) > 0):
        return False
    if clusters_table != "clusters" and update_active:
        su.drop_rel(con, "clusters")
    su.drop_rel(con, clusters_table)
    con.execute(f"ALTER TABLE _fused_inc_base_tbl RENAME TO {su.escape_identifier(clusters_table)}")
    return True


def _restore_base_view(raw_con: duckdb.DuckDBPyConnection, store: ProjectStore, clusters_table: str, *, update_active: bool, in_mem: bool) -> None:
    for tbl in {clusters_table, "clusters"} if update_active else {clusters_table}:
        su.drop_rel(raw_con, tbl)
    if not in_mem and hasattr(store, "hydrate_views"):
        store.hydrate_views(con=raw_con)
    if not su.table_exists(raw_con, clusters_table):
        raw_con.execute(f"CREATE OR REPLACE TABLE {su.escape_identifier(clusters_table)} AS {su.project_select_sql(raw_con, '_fused_inc_base')}")
    if clusters_table != "clusters" and update_active and not su.table_exists(raw_con, "clusters"):
        raw_con.execute(f'CREATE OR REPLACE VIEW "clusters" AS {su.project_select_sql(raw_con, clusters_table)}')


def rollback_incremental_staging(con: duckdb.DuckDBPyConnection, store: ProjectStore, *, clusters_table: str = "clusters") -> None:
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    in_mem = getattr(store, "in_memory", True)
    update_active = _should_mount_active_clusters(store, clusters_table)
    targets = {clusters_table, "clusters"} if update_active else {clusters_table}
    try:
        if _restore_base_tbl(raw_con, clusters_table, update_active=update_active):
            if clusters_table != "clusters" and update_active:
                raw_con.execute(f'CREATE OR REPLACE VIEW "clusters" AS {su.project_select_sql(raw_con, clusters_table)}')
        elif su.table_exists(raw_con, "_fused_inc_base"):
            _restore_base_view(raw_con, store, clusters_table, update_active=update_active, in_mem=in_mem)
        elif su.table_exists(raw_con, "_fused_inc_overlay"):
            for tbl in targets:
                su.drop_rel(raw_con, tbl)
    finally:
        _drop_incremental_staging_rels(raw_con)


def _model_version_variants(version: str) -> list[str]:
    v = str(version).strip()
    cands = [v, canonical_model_version_id(v)]
    if m := re.match(r"^v?(\d+)$", v, re.IGNORECASE | re.ASCII):
        n = int(m.group(1))
        cands.extend([f"v{n}", f"v{n:04d}", str(n), f"{n:04d}"])
    return list(dict.fromkeys(cands))


def _resolve_target_clusters_parquet(store: ProjectStore, clusters_table: str, model_version: str) -> Path:
    cache_dir = getattr(store, "cache_dir", store.project_dir / "cache")
    ver = canonical_model_version_id(model_version)
    existing_pq = next((p for v in _model_version_variants(ver) if (p := cache_dir / f"clusters_{v}.parquet").is_file()), None)
    if clusters_table.startswith("clusters_"):
        cand_pq = cache_dir / f"{clusters_table}.parquet"
        return cand_pq if cand_pq.is_file() or existing_pq is None else existing_pq
    return existing_pq or (cache_dir / f"clusters_{ver}.parquet")


def _persist_incremental_cluster_assignments(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    new_clusters_assigned: list[dict[str, Any]],
    clusters_table: str,
    model_version: str,
    *,
    is_ms: bool = False,
    source_canon_map: Mapping[str, str] | None = None,
    backup: _PersistBackupState | None = None,
) -> None:
    q_clusters = su.escape_identifier(clusters_table)
    update_active = _should_mount_active_clusters(store, clusters_table, model_version)
    try:
        merge_sql = _stage_incremental_overlay(con, new_clusters_assigned, clusters_table, is_ms=is_ms, source_canon_map=source_canon_map, update_active=update_active)
        target_pq = _resolve_target_clusters_parquet(store, clusters_table, model_version)
        if backup is not None and not getattr(store, "in_memory", True):
            backup.stage_parquet(target_pq)
        mount_target = "clusters" if update_active else clusters_table
        su.drop_rel(con, mount_target)
        store.write_parquet_atomic(merge_sql, target_pq, con=con, mount_view_as=mount_target)
        if update_active and clusters_table != "clusters":
            su.drop_rel(con, clusters_table)
            con.execute(f'CREATE OR REPLACE VIEW {q_clusters} AS\nSELECT cluster_id, unique_id FROM "clusters"')
        if target_pq.stem not in ("clusters", clusters_table) and _table_exists(con, target_pq.stem):
            su.drop_rel(con, target_pq.stem)
            con.execute(f"CREATE OR REPLACE VIEW {su.escape_identifier(target_pq.stem)} AS\nSELECT cluster_id, unique_id FROM {su.escape_identifier(mount_target)}")
    except Exception as exc:
        with contextlib.suppress(Exception):
            rollback_incremental_staging(con, store, clusters_table=clusters_table)
        logger.error("Failed updating %s table with incremental assignments: %s", clusters_table, exc)
        raise
    finally:
        _drop_cluster_staging_rels(con)


def _snapshot_inmem_clusters_before_persist(con: duckdb.DuckDBPyConnection, store: ProjectStore, clusters_table: str, model_version: str, backup: _PersistBackupState) -> None:
    if not getattr(store, "in_memory", True) and _resolve_target_clusters_parquet(store, clusters_table, model_version).is_file():
        return
    src = "_fused_inc_base" if _table_exists(con, "_fused_inc_base") else (clusters_table if _table_exists(con, clusters_table) else None)
    if src is not None:
        snap = f"_fused_inc_cl_snap_{backup.tok}"
        con.execute(f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(snap)} AS {su.project_select_sql(con, src)}")
        backup.inmem_cl_snap = snap


def _restore_parquet_backups(backup: _PersistBackupState) -> bool:
    had_disk_clusters = False
    for target_pq, bak_pq in reversed(backup.parquet_backups):
        if bak_pq is not None and bak_pq.is_file():
            with contextlib.suppress(Exception):
                su.replace_atomic(bak_pq, target_pq)
            if target_pq.name.startswith("clusters_"):
                had_disk_clusters = True
        else:
            with contextlib.suppress(OSError):
                target_pq.unlink(missing_ok=True)
    return had_disk_clusters


def _rollback_sqlite_bridges(store: ProjectStore, backup: _PersistBackupState) -> None:
    if not backup.created_bridge_ids or not hasattr(store, "uow"):
        return
    with contextlib.suppress(Exception), store.uow() as sess:
        sess.execute(delete(BridgeResolution).where(BridgeResolution.id.in_(backup.created_bridge_ids)))
        if backup.created_job_id is not None:
            sess.execute(delete(Job).where(Job.id == backup.created_job_id))


def _rollback_persist_backup_state(con: duckdb.DuckDBPyConnection, store: ProjectStore, clusters_table: str, *, update_active: bool, backup: _PersistBackupState) -> None:
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    _rollback_sqlite_bridges(store, backup)
    had_disk_clusters = _restore_parquet_backups(backup)
    if backup.scored_dir is not None:
        with contextlib.suppress(Exception):
            _mount_version_scored_views(raw_con, store, backup.scored_dir, update_active=update_active)
    if had_disk_clusters and not getattr(store, "in_memory", True) and hasattr(store, "hydrate_views"):
        with contextlib.suppress(Exception):
            store.hydrate_views(con=raw_con)
    elif backup.inmem_cl_snap and su.table_exists(raw_con, backup.inmem_cl_snap):
        with contextlib.suppress(Exception):
            su.drop_rel(raw_con, clusters_table)
            raw_con.execute(f"CREATE OR REPLACE TABLE {su.escape_identifier(clusters_table)} AS {su.project_select_sql(raw_con, backup.inmem_cl_snap)}")
            if clusters_table != "clusters" and update_active:
                su.drop_rel(raw_con, "clusters")
                raw_con.execute(f'CREATE OR REPLACE VIEW "clusters" AS {su.project_select_sql(raw_con, clusters_table)}')


def _cleanup_persist_backup_state(con: duckdb.DuckDBPyConnection, backup: _PersistBackupState) -> None:
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    for _, bak_pq in backup.parquet_backups:
        if bak_pq is not None:
            with contextlib.suppress(OSError):
                bak_pq.unlink(missing_ok=True)
    if backup.inmem_cl_snap:
        su.drop_rel(raw_con, backup.inmem_cl_snap)
    su.drop_rel(raw_con, "_fused_inc_bridge_uids")
    su.drop_rel(raw_con, "_fused_inc_new_cids")
    _drop_inc_tf_tables(raw_con)


def persist_incremental_results(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    assignments: list[dict[str, Any]],
    bridges: list[dict[str, Any]],
    *,
    clusters_table: str = "clusters",
    model_version: str = "v0001",
    total_records: int = 0,
    job_id: str | None = None,
    existing_edges_table: str = "scored_pairs",
    on_commit: Callable[[], None] | None = None,
    force_clusters_persist: bool = False,
) -> None:
    model_version = canonical_model_version_id(model_version)
    cfg = store.read_config() if hasattr(store, "read_config") else None
    is_ms = _detect_multisource(con, store, clusters_table, existing_edges_table)
    update_active = _should_mount_active_clusters(store, clusters_table, model_version)
    source_canon_map = _effective_source_canon_map(con, store, cfg)
    has_edge_changes = _table_exists(con, "_fused_inc_edges_overlay") or _table_exists(con, "_fused_inc_rescored_uids")
    should_persist_cl = force_clusters_persist or bool(assignments) or _table_exists(con, "_fused_inc_overlay")
    backup = _PersistBackupState()
    if should_persist_cl:
        _snapshot_inmem_clusters_before_persist(con, store, clusters_table, model_version, backup)
    try:
        if should_persist_cl:
            _persist_incremental_cluster_assignments(con, store, assignments, clusters_table, model_version, is_ms=is_ms, source_canon_map=source_canon_map, backup=backup)
        if has_edge_changes:
            _persist_incremental_scored_edges(con, store, existing_edges_table, model_version, cfg, source_canon_map, is_ms=is_ms, update_active=update_active, backup=backup)
        if bridges:
            backup.created_bridge_ids, backup.created_job_id = _persist_bridge_resolutions(store, bridges, total_records or len(assignments), job_id=job_id, model_version=model_version)
        if on_commit is not None:
            on_commit()
    except Exception:
        if backup.parquet_backups or backup.created_bridge_ids:
            _rollback_persist_backup_state(con, store, clusters_table, update_active=update_active, backup=backup)
        raise
    finally:
        _cleanup_persist_backup_state(con, backup)


def _prepare_records(new_records: Sequence[dict[str, Any]], is_ms: bool, uid_cols: Sequence[str] = (), source_uid_map: Mapping[str, str] | None = None, source_canon_map: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    all_src_pks = {v.lower() for v in source_uid_map.values()} if source_uid_map else set()
    default_uid_lowers = ({u.lower() for u in uid_cols} - all_src_pks) | {"id"} if all_src_pks else ({u.lower() for u in uid_cols} | {"id"})
    for rec in new_records:
        raw_u = _extract_uid(rec, uid_cols, source_uid_map=source_uid_map, source_canon_map=source_canon_map)
        base_u = raw_u if raw_u is not None else uuid.uuid4().hex[:8]
        rec_src = _ci_get(rec, "source_dataset")
        qual_u = _qualify_uid(base_u, rec_src, is_ms, source_canon_map)
        links = rec.get("candidate_links")
        _, src_uid = _record_uid_order(rec, uid_cols, source_uid_map, source_canon_map)
        if src_uid:
            own_pk_lowers = {src_uid.lower()}
        elif rec_src is not None and str(rec_src).strip() and all_src_pks:
            own_pk_lowers = default_uid_lowers
        else:
            own_pk_lowers = set() if all_src_pks else default_uid_lowers
        uid_updates = {k: qual_u for k in rec if k.lower() in own_pk_lowers} if raw_u is None or qual_u != raw_u else {}
        if is_ms and isinstance(links, list):
            q_links = [{**lnk, "target_uid": _qualify_uid(str(lnk["target_uid"]), _ci_get(lnk, "target_source_dataset", "source_dataset"), True, source_canon_map)} if lnk.get("target_uid") is not None else lnk for lnk in links]
            prepared.append({**rec, **uid_updates, "unique_id": qual_u, "candidate_links": q_links})
        elif raw_u is None or qual_u != raw_u:
            prepared.append({**rec, **uid_updates, "unique_id": qual_u})
        else:
            prepared.append(rec)
    return prepared


def _link_cluster_id(lnk: Mapping[str, Any], existing_cl: Mapping[str, str], ex_ci: Mapping[str, str], src_canon_map: Mapping[str, str], *, is_ms: bool) -> str | None:
    if lnk.get("cluster_id") is not None:
        return str(lnk["cluster_id"])
    if (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None:
        return None
    raw_cid = existing_cl.get(t_norm) or (ex_ci.get(_lower_pfx(t_norm, is_ms=is_ms, source_canon_map=src_canon_map)) if (is_ms or src_canon_map) else None)
    return str(raw_cid) if raw_cid is not None else None


def _matched_cluster_weights_for_links(qual: Sequence[Mapping[str, Any]], existing_cl: Mapping[str, str], ex_ci: Mapping[str, str], src_canon_map: Mapping[str, str], *, is_ms: bool) -> dict[str, float]:
    weights: dict[str, float] = {}
    for lnk in qual:
        if (cid := _link_cluster_id(lnk, existing_cl, ex_ci, src_canon_map, is_ms=is_ms)) is not None:
            w = round(float(lnk["match_weight"]) if lnk.get("match_weight") is not None else 0.0, 4)
            weights[cid] = max(weights[cid], w) if cid in weights else w
    return dict(sorted(weights.items()))


def _is_bridge_target_link(lnk: Mapping[str, Any], bridge_uids: AbstractSet[str], src_canon_map: Mapping[str, str], *, is_ms: bool) -> bool:
    if (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None:
        return False
    if t_norm in bridge_uids:
        return True
    return (is_ms or bool(src_canon_map)) and _lower_pfx(t_norm, is_ms=is_ms, source_canon_map=src_canon_map) in bridge_uids


def _bridge_src_and_bare_uid(uid: str, rec: Mapping[str, Any], src_canon_map: Mapping[str, str], *, is_ms: bool) -> tuple[str, str]:
    rec_src = _ci_get(rec, "source_dataset")
    fallback = uid.split(":", 1)[0] if (is_ms and ":" in uid) else "delta"
    raw_src = _strip_src_pfx(str(rec_src if rec_src is not None else fallback).strip() or "delta")
    canon_src = src_canon_map.get(raw_src.lower(), raw_src)
    return canon_src, _bare_from_qualified(uid, canon_src, uid, is_ms=is_ms)


def _build_bridge_item(
    uid: str, rec: Mapping[str, Any], qual: Sequence[Mapping[str, Any]], matched: list[str], src_canon_map: Mapping[str, str], model_version: str, *, match_weights: Mapping[str, float] | None = None, is_ms: bool = False
) -> dict[str, Any]:
    canon_src, bare_uid = _bridge_src_and_bare_uid(uid, rec, src_canon_map, is_ms=is_ms)
    weights = {cid: round(float(match_weights[cid]), 4) for cid in matched if match_weights and cid in match_weights}
    return {
        "uid": bare_uid,
        "src": canon_src,
        "candidate_cluster_ids": list(matched),
        "match_weights": weights,
        "cluster_id_a": matched[0],
        "cluster_id_b": matched[1],
        "bridge_weight": max((float(lnk.get("match_weight", 0.0)) for lnk in qual), default=max(weights.values(), default=0.0)),
        "status": "pending",
        "model_version": model_version,
    }


def _qualifying_record_links(uid: str, cand_links: Sequence[dict[str, Any]], src_canon_map: Mapping[str, str], *, is_ms: bool, is_link_only: bool, threshold_weight: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for lnk in cand_links:
        if float(lnk.get("match_weight", -10.0)) < float(threshold_weight):
            continue
        if is_link_only and ((t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None or not _is_cross_source_pair(uid, t_norm)):
            continue
        out.append(lnk)
    return out


def _link_shared_new_cids(adj: list[set[int]], new_cids_by_idx: Sequence[AbstractSet[str]]) -> None:
    by_cid: dict[str, list[int]] = {}
    for idx, nc_set in enumerate(new_cids_by_idx):
        for nc in nc_set:
            by_cid.setdefault(nc, []).append(idx)
    for idxs in by_cid.values():
        for other in idxs[1:]:
            adj[idxs[0]].add(other)
            adj[other].add(idxs[0])


def _build_batch_adj(staged: Sequence[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]], src_canon_map: Mapping[str, str], *, is_ms: bool, new_cids_by_idx: Sequence[AbstractSet[str]] = ()) -> list[set[int]]:
    use_cmp = is_ms or bool(src_canon_map)
    uid_to_idxs: dict[str, list[int]] = {}
    for idx, (_, uid, _, _) in enumerate(staged):
        if uid:
            u_k = _lower_pfx(uid, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else uid
            uid_to_idxs.setdefault(u_k, []).append(idx)
    adj: list[set[int]] = [set() for _ in staged]
    for idx, (_, _, qual, _) in enumerate(staged):
        for lnk in qual:
            if (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is None:
                continue
            t_k = _lower_pfx(t_norm, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else t_norm
            for nbr in uid_to_idxs.get(t_k, ()):
                if nbr != idx:
                    adj[idx].add(nbr)
                    adj[nbr].add(idx)
    _link_shared_new_cids(adj, new_cids_by_idx)
    return adj


def _collect_batch_component(start: int, adj: Sequence[set[int]], staged: Sequence[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]], seen: set[int]) -> tuple[list[int], dict[str, float]]:
    stack = [start]
    seen.add(start)
    comp: list[int] = []
    merged_w: dict[str, float] = {}
    while stack:
        cur = stack.pop()
        comp.append(cur)
        for cid, w in staged[cur][3].items():
            merged_w[cid] = max(merged_w[cid], w) if cid in merged_w else w
        for nbr in adj[cur]:
            if nbr not in seen:
                seen.add(nbr)
                stack.append(nbr)
    return comp, merged_w


def _find_batch_bridge_components(
    staged: Sequence[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]], src_canon_map: Mapping[str, str], *, is_ms: bool, new_cids_by_idx: Sequence[AbstractSet[str]] = ()
) -> dict[int, dict[str, float]]:
    adj = _build_batch_adj(staged, src_canon_map, is_ms=is_ms, new_cids_by_idx=new_cids_by_idx)
    seen: set[int] = set()
    bridge_by_idx: dict[int, dict[str, float]] = {}
    for start in range(len(staged)):
        if start in seen:
            continue
        comp, merged_w = _collect_batch_component(start, adj, staged, seen)
        if len(merged_w) >= 2:
            ordered_w = dict(sorted(merged_w.items()))
            for k in comp:
                bridge_by_idx[k] = ordered_w
    return bridge_by_idx


def _stage_partition_inputs(
    recs: Sequence[dict[str, Any]],
    edges_by_uid: Mapping[str, list[dict[str, Any]]],
    existing_cl: Mapping[str, str],
    uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    is_link_only: bool,
    threshold_weight: float,
    bridge_uids: AbstractSet[str],
    in_job_new_cids: AbstractSet[str],
) -> tuple[list[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]], list[set[str]]]:
    ex_ci = {_lower_pfx(k, is_ms=is_ms, source_canon_map=src_canon_map): v for k, v in existing_cl.items()} if (is_ms or src_canon_map) else existing_cl
    staged: list[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]] = []
    new_cids_by_idx: list[set[str]] = []
    for rec in recs:
        uid = str(u) if (u := _extract_uid(rec, uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is not None else ""
        raw_qual = _qualifying_record_links(uid, rec.get("candidate_links") or edges_by_uid.get(uid, []), src_canon_map, is_ms=is_ms, is_link_only=is_link_only, threshold_weight=threshold_weight)
        qual = [lnk for lnk in raw_qual if not _is_bridge_target_link(lnk, bridge_uids, src_canon_map, is_ms=is_ms)] if bridge_uids else raw_qual
        matched_weights = _matched_cluster_weights_for_links(qual, existing_cl, ex_ci, src_canon_map, is_ms=is_ms)
        pre_weights = {cid: w for cid, w in matched_weights.items() if cid not in in_job_new_cids} if in_job_new_cids else matched_weights
        new_cids_by_idx.append({cid for cid in matched_weights if cid in in_job_new_cids} if in_job_new_cids else set())
        staged.append((rec, uid, qual, pre_weights))
    return staged, new_cids_by_idx


def _collect_in_batch_targets(
    staged: Sequence[tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, float]]], bridge_comp_w: Mapping[int, Any], bridge_uids: AbstractSet[str], src_canon_map: Mapping[str, str], *, is_ms: bool
) -> set[str]:
    targets: set[str] = set()
    for idx, (_, _, qual, _) in enumerate(staged):
        if idx in bridge_comp_w:
            continue
        for lnk in qual:
            if bridge_uids and _is_bridge_target_link(lnk, bridge_uids, src_canon_map, is_ms=is_ms):
                continue
            if (t_norm := _resolved_target_uid(lnk, is_ms, src_canon_map)) is not None:
                targets.add(_uid_cmp_key(t_norm, is_ms=is_ms, src_canon_map=src_canon_map))
    return targets


def _partition_incremental_records(
    recs: Sequence[dict[str, Any]],
    edges_by_uid: Mapping[str, list[dict[str, Any]]],
    existing_cl: Mapping[str, str],
    uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    is_link_only: bool = False,
    threshold_weight: float,
    model_version: str,
    pending_bridge_uids: AbstractSet[str] = frozenset(),
    in_job_new_cids: AbstractSet[str] = frozenset(),
    rescored_prior_uids: AbstractSet[str] = frozenset(),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str], list[tuple[str, list[dict[str, Any]]]]]:
    assigned, bridges, touched_cids, sg_records = list[dict[str, Any]](), list[dict[str, Any]](), set[str](), list[tuple[str, list[dict[str, Any]]]]()
    bridge_uids: set[str] = set(pending_bridge_uids)
    staged, new_cids_by_idx = _stage_partition_inputs(
        recs, edges_by_uid, existing_cl, uid_cols, src_uid_map, src_canon_map, is_ms=is_ms, is_link_only=is_link_only, threshold_weight=threshold_weight, bridge_uids=bridge_uids, in_job_new_cids=in_job_new_cids
    )
    bridge_comp_w = {} if is_link_only else _find_batch_bridge_components(staged, src_canon_map, is_ms=is_ms, new_cids_by_idx=new_cids_by_idx)
    for idx in bridge_comp_w:
        uid = staged[idx][1]
        bridge_uids.add(uid)
        bridge_uids.add(_uid_cmp_key(uid, is_ms=is_ms, src_canon_map=src_canon_map))
    in_batch_targets = _collect_in_batch_targets(staged, bridge_comp_w, bridge_uids, src_canon_map, is_ms=is_ms)
    for idx, (rec, uid, qual, _) in enumerate(staged):
        if (comp_mw := bridge_comp_w.get(idx)) is not None:
            matched = list(comp_mw)
            touched_cids.update(matched)
            bridges.append(_build_bridge_item(uid, rec, qual, matched, src_canon_map, model_version, match_weights=comp_mw, is_ms=is_ms))
            assigned.append({"unique_id": uid, "cluster_id": uid, "status": "bridge_pending"})
            continue
        kept = [lnk for lnk in qual if not _is_bridge_target_link(lnk, bridge_uids, src_canon_map, is_ms=is_ms)] if bridge_uids else qual
        u_cmp = _uid_cmp_key(uid, is_ms=is_ms, src_canon_map=src_canon_map)
        if kept or u_cmp in rescored_prior_uids or u_cmp in in_batch_targets:
            sg_records.append((uid, kept))
        else:
            assigned.append({"unique_id": uid, "cluster_id": uid, "status": "singleton"})
    return assigned, bridges, touched_cids, sg_records


def _is_incremental_link_only(store: ProjectStore | None, cfg: Mapping[str, Any] | None, model_version: str, *, is_ms: bool) -> bool:
    if not is_ms:
        return False
    loaded = _load_incremental_model_settings(store, cfg, model_version)
    raw_lt = (loaded or {}).get("link_type") or (cfg or {}).get("link_mode")
    return su.normalize_link_mode(raw_lt, default="link_and_dedupe") in ("link", "link_only")


def _sqlite_bridge_matches_version(jparams: Any, canon_mv: str, *, is_active: bool) -> bool:
    if isinstance(jparams, Mapping) and (raw_mv := str(jparams.get("model_version") or "").strip()):
        return canonical_model_version_id(raw_mv) == canon_mv
    return is_active


def _load_pending_bridge_uids(con: duckdb.DuckDBPyConnection, store: ProjectStore | None, clusters_table: str, model_version: str, src_canon_map: Mapping[str, str], *, is_ms: bool) -> set[str]:
    out: set[str] = set()
    use_cmp = is_ms or bool(src_canon_map)
    if _table_exists(con, "_fused_inc_bridge_uids"):
        for (u_val,) in con.execute("SELECT uid FROM _fused_inc_bridge_uids").fetchall():
            u_s = str(u_val)
            out.add(u_s)
            if use_cmp:
                out.add(_lower_pfx(u_s, is_ms=is_ms, source_canon_map=src_canon_map))
    if store is not None and hasattr(store, "get_sqlite_session"):
        canon_mv = canonical_model_version_id(model_version)
        is_active = _should_mount_active_clusters(store, clusters_table, model_version)
        with contextlib.suppress(Exception), store.get_sqlite_session() as sess:
            rows = sess.execute(select(BridgeResolution.uid, BridgeResolution.src, Job.params_json).outerjoin(Job, BridgeResolution.incremental_job_id == Job.id).where(BridgeResolution.status == "pending")).all()
            for b_uid, b_src, jparams in rows:
                if _sqlite_bridge_matches_version(jparams, canon_mv, is_active=is_active):
                    q_u = _qualify_uid(str(b_uid), b_src, is_ms, src_canon_map)
                    out.add(q_u)
                    if use_cmp:
                        out.add(_lower_pfx(q_u, is_ms=is_ms, source_canon_map=src_canon_map))
    return out


def _stage_pending_bridge_uids(con: duckdb.DuckDBPyConnection, bridges: Sequence[Mapping[str, Any]], src_canon_map: Mapping[str, str], *, is_ms: bool) -> None:
    if not bridges:
        return
    con.execute("CREATE TABLE IF NOT EXISTS _fused_inc_bridge_uids (uid VARCHAR)")
    uids = list(dict.fromkeys(_qualify_uid(str(b["uid"]), b.get("src"), is_ms, src_canon_map) for b in bridges if b.get("uid") is not None))
    if not uids:
        return
    _register_arrow_temp_table(con, "_fused_inc_bridge_batch", {"uid": uids}, pa.schema([("uid", pa.string())]))
    try:
        con.execute("INSERT INTO _fused_inc_bridge_uids SELECT b.uid FROM _fused_inc_bridge_batch b WHERE NOT EXISTS (SELECT 1 FROM _fused_inc_bridge_uids e WHERE e.uid = b.uid)")
    finally:
        su.drop_rel(con, "_fused_inc_bridge_batch")


def _load_in_job_new_cids(con: duckdb.DuckDBPyConnection) -> set[str]:
    if not _table_exists(con, "_fused_inc_new_cids"):
        return set()
    return {str(r[0]) for r in con.execute("SELECT cluster_id FROM _fused_inc_new_cids").fetchall() if r[0] is not None}


def _stage_in_job_new_cids(con: duckdb.DuckDBPyConnection, assigned: Sequence[Mapping[str, Any]]) -> None:
    cids = list(dict.fromkeys(str(a["cluster_id"]) for a in assigned if a.get("status") in ("singleton", "joined") and a.get("cluster_id") is not None))
    if not cids:
        return
    con.execute("CREATE TABLE IF NOT EXISTS _fused_inc_new_cids (cluster_id VARCHAR)")
    _register_arrow_temp_table(con, "_fused_inc_new_cids_batch", {"cluster_id": cids}, pa.schema([("cluster_id", pa.string())]))
    try:
        anti_base = " AND NOT EXISTS (SELECT 1 FROM _fused_inc_base b WHERE CAST(b.cluster_id AS VARCHAR) = nb.cluster_id)" if _table_exists(con, "_fused_inc_base") else ""
        con.execute(f"INSERT INTO _fused_inc_new_cids SELECT nb.cluster_id FROM _fused_inc_new_cids_batch nb WHERE NOT EXISTS (SELECT 1 FROM _fused_inc_new_cids e WHERE e.cluster_id = nb.cluster_id){anti_base}")
    finally:
        su.drop_rel(con, "_fused_inc_new_cids_batch")


def _fetch_prior_clusters_for_uids(con: duckdb.DuckDBPyConnection, clusters_table: str, rescored_pairs: Sequence[tuple[str, str]], *, is_ms: bool, source_canon_map: Mapping[str, str] | None) -> dict[str, str]:
    if not rescored_pairs or not _table_exists(con, clusters_table):
        return {}
    use_cmp = is_ms or bool(source_canon_map)
    query_cmp = list(dict.fromkeys(_uid_cmp_key(q_u, is_ms=is_ms, src_canon_map=source_canon_map) for q_u, _ in rescored_pairs))
    cl_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
    uid_cmp_sql = _clusters_uid_sql(cl_cols, is_ms=is_ms, source_canon_map=source_canon_map, lower_pfx=use_cmp)
    q = f"SELECT {uid_cmp_sql}, CAST(cluster_id AS VARCHAR) FROM {su.escape_identifier(clusters_table)} WHERE {uid_cmp_sql} IN (SELECT UNNEST(?::VARCHAR[]))"
    return {str(r[0]): str(r[1]) for r in con.execute(q, [query_cmp]).fetchall()}


def _resolve_non_subgraph_cid_collisions(con: duckdb.DuckDBPyConnection, clusters_table: str, assigned: list[dict[str, Any]], touched_cids: AbstractSet[str], *, is_ms: bool, source_canon_map: Mapping[str, str] | None) -> set[str]:
    if not assigned:
        return set()
    use_cmp = is_ms or bool(source_canon_map)
    cand_cids = {str(a["cluster_id"]) for a in assigned}
    cid_owners: dict[str, set[str]] = {}
    if _table_exists(con, clusters_table):
        cl_cols = {c.lower() for c in su.describe_cols(con, clusters_table)}
        uid_cmp_sql = _clusters_uid_sql(cl_cols, is_ms=is_ms, source_canon_map=source_canon_map, lower_pfx=use_cmp)
        q = f"SELECT CAST(cluster_id AS VARCHAR), {uid_cmp_sql} FROM {su.escape_identifier(clusters_table)} WHERE CAST(cluster_id AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))"
        for cid_r, uid_r in con.execute(q, [list(cand_cids)]).fetchall():
            cid_owners.setdefault(str(cid_r), set()).add(str(uid_r))
    check_exists = _make_cid_exists_checker(con, clusters_table)
    used_cids: set[str] = set()
    for item in assigned:
        cid = str(item["cluster_id"])
        u_cmp = _uid_cmp_key(str(item["unique_id"]), is_ms=is_ms, src_canon_map=source_canon_map)
        other_owners = cid_owners.get(cid, set()) - {u_cmp}
        collides = cid in used_cids or bool(other_owners) or (item.get("status") == "bridge_pending" and cid in touched_cids)
        if collides:
            forbidden = used_cids | set(touched_cids) | set(cid_owners)
            cid = _next_available_cid([], cid, forbidden, check_exists=check_exists)
            item["cluster_id"] = cid
        used_cids.add(cid)
    return used_cids


def _refresh_bridges_after_rescore(
    bridges: list[dict[str, Any]],
    recs: Sequence[dict[str, Any]],
    edges_by_uid: Mapping[str, list[dict[str, Any]]],
    existing_cl: Mapping[str, str],
    sg_ass: Sequence[Mapping[str, Any]],
    rescored_prior_cids: AbstractSet[str],
    uid_cols: Sequence[str],
    src_uid_map: Mapping[str, str],
    src_canon_map: Mapping[str, str],
    *,
    is_ms: bool,
    threshold_weight: float,
    pending_bridge_uids: AbstractSet[str],
    in_job_new_cids: AbstractSet[str],
) -> None:
    if not bridges or not sg_ass or not any(cid in rescored_prior_cids for b in bridges for cid in b.get("candidate_cluster_ids", ())):
        return
    post_cl = {**existing_cl, **{str(a["unique_id"]): str(a["cluster_id"]) for a in sg_ass}}
    staged, new_cids_by_idx = _stage_partition_inputs(
        recs, edges_by_uid, post_cl, uid_cols, src_uid_map, src_canon_map, is_ms=is_ms, is_link_only=False, threshold_weight=threshold_weight, bridge_uids=pending_bridge_uids, in_job_new_cids=in_job_new_cids
    )
    comp_by_idx = _find_batch_bridge_components(staged, src_canon_map, is_ms=is_ms, new_cids_by_idx=new_cids_by_idx)
    by_uid_mw = {_uid_cmp_key(staged[idx][1], is_ms=is_ms, src_canon_map=src_canon_map): mw for idx, mw in comp_by_idx.items()}
    for b in bridges:
        q_u = _qualify_uid(str(b["uid"]), b.get("src"), is_ms, src_canon_map)
        if (mw := by_uid_mw.get(_uid_cmp_key(q_u, is_ms=is_ms, src_canon_map=src_canon_map))) is not None and len(mw) >= 2:
            matched = list(mw)
            b["candidate_cluster_ids"] = matched
            b["match_weights"] = {cid: round(float(mw[cid]), 4) for cid in matched}
            b["cluster_id_a"], b["cluster_id_b"] = matched[0], matched[1]


def _stage_unpersisted_incremental(con: duckdb.DuckDBPyConnection, assigned: list[dict[str, Any]], bridges: list[dict[str, Any]], clusters_table: str, src_canon_map: Mapping[str, str], *, is_ms: bool, update_active: bool) -> None:
    if bridges:
        _stage_pending_bridge_uids(con, bridges, src_canon_map, is_ms=is_ms)
    if assigned:
        merge_sql = _stage_incremental_overlay(con, assigned, clusters_table, is_ms=is_ms, source_canon_map=src_canon_map, update_active=update_active)
        _stage_in_job_new_cids(con, assigned)
        targets = {clusters_table, "clusters"} if (clusters_table != "clusters" and update_active) else {clusters_table}
        for tbl in targets:
            su.drop_rel(con, tbl)
            con.execute(f"CREATE OR REPLACE VIEW {su.escape_identifier(tbl)} AS\n{merge_sql}")


def match_incremental_subgraph(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    new_records: Sequence[dict[str, Any]],
    *,
    clusters_table: str = "clusters",
    existing_edges_table: str = "scored_pairs",
    threshold_weight: float = 0.0,
    model_version: str = "v0001",
    persist: bool = True,
    job_id: str | None = None,
    force_rescore: bool = False,
) -> dict[str, Any]:
    model_version = canonical_model_version_id(model_version)
    cfg = store.read_config() if hasattr(store, "read_config") else None
    uid_cols, src_uid_map, src_canon_map = _configured_uid_cols(cfg), _configured_source_uid_map(cfg), _effective_source_canon_map(con, store, cfg)
    is_ms = _detect_multisource(con, store, clusters_table, existing_edges_table)
    is_link_only = _is_incremental_link_only(store, cfg, model_version, is_ms=is_ms)
    pending_bridge_uids = set[str]() if is_link_only else _load_pending_bridge_uids(con, store, clusters_table, model_version, src_canon_map, is_ms=is_ms)
    in_job_new_cids = set[str]() if is_link_only else _load_in_job_new_cids(con)
    recs = _prepare_records(new_records, is_ms, uid_cols=uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)
    scored_rows: list[tuple[str, str, str, str, str, str, float, float]] = []
    rescored_uids: list[tuple[str, str]] = []
    edges_by_uid = _find_missing_link_edges(
        con,
        existing_edges_table,
        recs,
        store=store,
        clusters_table=clusters_table,
        threshold_weight=threshold_weight,
        model_version=model_version,
        is_ms=is_ms,
        cfg=cfg,
        uid_cols=uid_cols,
        force_rescore=force_rescore,
        scored_rows_out=scored_rows,
        rescored_uids_out=rescored_uids,
        keep_tf_tables=not persist,
    )
    if rescored_uids:
        _stage_rescored_uids(con, rescored_uids, src_canon_map, is_ms=is_ms)
    if scored_rows:
        _stage_incremental_edges_overlay(con, scored_rows)
    rescored_prior_cl = _fetch_prior_clusters_for_uids(con, clusters_table, rescored_uids, is_ms=is_ms, source_canon_map=src_canon_map)
    rescored_prior_cids = set(rescored_prior_cl.values())
    rescored_cmp_uids = {_uid_cmp_key(q_u, is_ms=is_ms, src_canon_map=src_canon_map) for q_u, _ in rescored_uids}
    existing_cl = _fetch_existing_clusters_for_targets(con, clusters_table, recs, edges_by_uid, is_ms=is_ms, source_canon_map=src_canon_map, uid_cols=uid_cols, source_uid_map=src_uid_map, pending_bridge_uids=pending_bridge_uids)
    if rescored_cmp_uids:
        existing_cl = {k: v for k, v in existing_cl.items() if _uid_cmp_key(k, is_ms=is_ms, src_canon_map=src_canon_map) not in rescored_cmp_uids}
    assigned, bridges, touched_cids, sg_records = _partition_incremental_records(
        recs,
        edges_by_uid,
        existing_cl,
        uid_cols,
        src_uid_map,
        src_canon_map,
        is_ms=is_ms,
        is_link_only=is_link_only,
        threshold_weight=threshold_weight,
        model_version=model_version,
        pending_bridge_uids=pending_bridge_uids,
        in_job_new_cids=in_job_new_cids,
        rescored_prior_uids=set(rescored_prior_cl),
    )
    reserved_non_sg = _resolve_non_subgraph_cid_collisions(con, clusters_table, assigned, touched_cids | rescored_prior_cids, is_ms=is_ms, source_canon_map=src_canon_map)
    if sg_records or rescored_prior_cids:
        br_exclude = {_uid_cmp_key(str(a["unique_id"]), is_ms=is_ms, src_canon_map=src_canon_map) for a in assigned if a.get("status") == "bridge_pending"} | {str(a["unique_id"]) for a in assigned if a.get("status") == "bridge_pending"}
        sg_ass, sg_t = _recluster_induced_subgraph(
            con,
            sg_records,
            existing_cl,
            clusters_table,
            is_ms=is_ms,
            source_canon_map=src_canon_map,
            is_link_only=is_link_only,
            existing_edges_table=existing_edges_table,
            eff_uid_cols=uid_cols,
            threshold_weight=threshold_weight,
            cfg=cfg,
            extra_touched_cids=rescored_prior_cids,
            rescored_prior_cids=rescored_prior_cids,
            rescored_cmp_uids=rescored_cmp_uids,
            exclude_nodes=br_exclude,
            reserved_cids=reserved_non_sg,
            store=store,
        )
        assigned.extend(sg_ass)
        touched_cids.update(sg_t)
        _refresh_bridges_after_rescore(
            bridges,
            recs,
            edges_by_uid,
            existing_cl,
            sg_ass,
            rescored_prior_cids,
            uid_cols,
            src_uid_map,
            src_canon_map,
            is_ms=is_ms,
            threshold_weight=threshold_weight,
            pending_bridge_uids=pending_bridge_uids,
            in_job_new_cids=in_job_new_cids,
        )
    update_active = _should_mount_active_clusters(store, clusters_table, model_version)
    if persist:
        persist_incremental_results(
            con, store, assigned, bridges, clusters_table=clusters_table, model_version=model_version, total_records=len(new_records), job_id=job_id, existing_edges_table=existing_edges_table, force_clusters_persist=True
        )
    else:
        _stage_unpersisted_incremental(con, assigned, bridges, clusters_table, src_canon_map, is_ms=is_ms, update_active=update_active)
    return {"assigned": assigned, "touched_clusters": sorted(touched_cids), "bridges_queued": bridges}


_PROB_EPS: float = 1e-6


def _clamp_prob(val: float) -> float:
    return min(max(float(val), _PROB_EPS), 1.0 - _PROB_EPS)


def _cluster_overlaps(members: AbstractSet[str], member_to_old: Mapping[str, list[int]]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for member in members:
        for old_i in member_to_old.get(member, ()):
            counts[old_i] = counts.get(old_i, 0) + 1
    return counts


def _bipartite_overlap_edges(old_clusters: Mapping[str, set[str]], old_ids: Sequence[str], new_clusters: Sequence[set[str]]) -> tuple[list[tuple[int, int]], list[float]]:
    member_to_old: dict[str, list[int]] = {}
    for i, cid in enumerate(old_ids):
        for member in old_clusters[cid]:
            member_to_old.setdefault(member, []).append(i)
    n_old = len(old_ids)
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    for j, members in enumerate(new_clusters):
        for old_i, ov in _cluster_overlaps(members, member_to_old).items():
            edges.append((old_i, n_old + j))
            weights.append(float(ov))
    return edges, weights


def match_cluster_ids_hungarian(old_clusters: Mapping[str, set[str]], new_clusters: Sequence[set[str]]) -> list[str | None]:
    """Match new clusters to prior cluster IDs via exact maximum-overlap bipartite matching."""
    n_new = len(new_clusters)
    if not old_clusters or n_new == 0:
        return [None] * n_new
    old_ids = sorted(old_clusters)
    edges, weights = _bipartite_overlap_edges(old_clusters, old_ids, new_clusters)
    if not edges:
        return [None] * n_new
    import igraph as ig  # type: ignore[import-untyped]

    n_old = len(old_ids)
    graph = ig.Graph.Bipartite([0] * n_old + [1] * n_new, edges)
    matching = graph.maximum_bipartite_matching(weights=weights)
    result: list[str | None] = [None] * n_new
    for edge in matching.edges():
        u, v = int(edge.source), int(edge.target)
        old_i, new_j = (u, v - n_old) if u < n_old else (v, u - n_old)
        result[new_j] = old_ids[old_i]
    return result


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _ref_moments(vectors: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    n = len(vectors)
    d = len(vectors[0])
    means = [sum(float(row[j]) for row in vectors) / n for j in range(d)]
    scales: list[float] = []
    for j in range(d):
        var = sum((float(row[j]) - means[j]) ** 2 for row in vectors) / n
        std = math.sqrt(var)
        scales.append(std if std > _PROB_EPS else 1.0)
    return means, scales


def _logistic_step(samples: Sequence[tuple[list[float], float]], theta: list[float], bias: float, l2_reg: float, lr: float) -> tuple[list[float], float]:
    n = float(len(samples))
    d = len(theta)
    grad_w = [0.0] * d
    grad_b = 0.0
    for vec, label in samples:
        pred = _sigmoid(bias + sum(w * x for w, x in zip(theta, vec, strict=True)))
        err = pred - label
        grad_b += err
        for j in range(d):
            grad_w[j] += err * vec[j]
    new_theta = [theta[j] - lr * (grad_w[j] / n + l2_reg * theta[j]) for j in range(d)]
    return new_theta, bias - lr * (grad_b / n)


def _fit_logistic_l2(x_pos: Sequence[list[float]], x_neg: Sequence[list[float]], *, l2_reg: float, lr: float = 0.5, epochs: int = 30) -> tuple[list[float], float]:
    samples = [(v, 1.0) for v in x_pos] + [(v, 0.0) for v in x_neg]
    theta = [0.0] * len(samples[0][0])
    bias = 0.0
    for _ in range(epochs):
        theta, bias = _logistic_step(samples, theta, bias, l2_reg, lr)
    return theta, bias


def _binomial_e_value(k: int, n: int, alternatives: Sequence[float]) -> float:
    if n <= 0:
        return 1.0
    terms = [math.exp(min(k * math.log(2.0 * q) + (n - k) * math.log(2.0 * (1.0 - q)), 700.0)) for q in alternatives]
    return sum(terms) / len(terms)


@dataclass(frozen=True, slots=True)
class DriftMonitorStep:
    """Result of one Sequential E-C2ST update step."""

    step: int
    e_value: float
    wealth: float
    accuracy: float
    alarmed: bool


class SequentialEC2STMonitor:
    """Pure-Python online L2-regularized logistic e-process monitor over gamma_* vectors.

    Recommended ``len(reference_vectors) >= 100`` so train/eval halves remain representative.
    """

    def __init__(self, reference_vectors: Sequence[Sequence[float]], *, feature_names: Sequence[str] | None = None, alpha: float = 0.05, alternatives: Sequence[float] = (0.55, 0.60, 0.65), l2_reg: float = 0.1, seed: int = 42) -> None:
        if not reference_vectors or not reference_vectors[0]:
            raise ValueError("reference_vectors must be non-empty")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if not alternatives or any(not (0.5 < q < 1.0) for q in alternatives):
            raise ValueError("alternatives must contain accuracies in (0.5, 1)")
        d = len(reference_vectors[0])
        names = tuple(feature_names) if feature_names is not None else tuple(f"gamma_{i}" for i in range(d))
        if len(names) != d:
            raise ValueError("feature_names length must match vector dimension")
        self._dim = d
        self.feature_names = names
        self._rng = random.Random(seed)
        raw_ref = list(reference_vectors)
        if len(raw_ref) >= 2:
            self._rng.shuffle(raw_ref)
            mid = len(raw_ref) // 2
            raw_eval = raw_ref[:mid]
            raw_train = raw_ref[mid:]
        else:
            raw_eval = raw_ref
            raw_train = raw_ref
        self._means, self._scales = _ref_moments(raw_train)
        self._ref_eval = [self._standardize(row) for row in raw_eval]
        self._ref_train = [self._standardize(row) for row in raw_train]
        self._alternatives = tuple(float(q) for q in alternatives)
        self._l2_reg = float(l2_reg)
        self.alarm_threshold: float = 1.0 / alpha
        self.wealth: float = 1.0
        self.alarmed: bool = False
        self.steps: int = 0
        self.theta: list[float] = [0.0] * d
        self.bias: float = 0.0
        self._fitted: bool = False

    def _standardize(self, vec: Sequence[float]) -> list[float]:
        if len(vec) != self._dim:
            raise ValueError(f"Expected vector of dimension {self._dim}, got {len(vec)}")
        return [(float(vec[j]) - self._means[j]) / self._scales[j] for j in range(self._dim)]

    def _sample_ref_slice(self, pool: Sequence[list[float]], n: int) -> list[list[float]]:
        if n <= len(pool):
            return self._rng.sample(pool, n)
        return self._rng.choices(pool, k=n)

    def _score(self, vec: Sequence[float]) -> float:
        return self.bias + sum(w * x for w, x in zip(self.theta, vec, strict=True))

    def _eval_pairwise(self, batch_std: Sequence[list[float]], ref_std: Sequence[list[float]]) -> int:
        wins = 0
        for xb, xr in zip(batch_std, ref_std, strict=True):
            diff = self._score(xb) - self._score(xr)
            if diff > 0.0 or (diff == 0.0 and self._rng.random() < 0.5):
                wins += 1
        return wins

    def update(self, batch_vectors: Sequence[Sequence[float]]) -> DriftMonitorStep:
        """Evaluate predictable classifier on batch vs fresh reference slice, then refit."""
        if not batch_vectors:
            return DriftMonitorStep(step=self.steps, e_value=1.0, wealth=self.wealth, accuracy=0.5, alarmed=self.alarmed)
        batch_std = [self._standardize(row) for row in batch_vectors]
        m = len(batch_std)
        if self._fitted:
            wins = self._eval_pairwise(batch_std, self._sample_ref_slice(self._ref_eval, m))
            e_val = _binomial_e_value(wins, m, self._alternatives)
            acc = wins / m
            self.wealth *= e_val
            if self.wealth >= self.alarm_threshold:
                self.alarmed = True
        else:
            e_val = 1.0
            acc = 0.5
        self.theta, self.bias = _fit_logistic_l2(batch_std, self._sample_ref_slice(self._ref_train, m), l2_reg=self._l2_reg)
        self._fitted = True
        self.steps += 1
        return DriftMonitorStep(step=self.steps, e_value=e_val, wealth=self.wealth, accuracy=acc, alarmed=self.alarmed)

    def top_drift_features(self, k: int = 2) -> list[tuple[str, float]]:
        """Return top-k (feature_name, |theta|) pairs sorted by descending |theta|."""
        ranked = sorted(((name, abs(w)) for name, w in zip(self.feature_names, self.theta, strict=True)), key=lambda item: (-item[1], item[0]))
        return ranked[: max(0, k)]


def update_online_em_m_gated(m_hat: float, obs_rate: float, step: int, *, shock_threshold: float = 0.25, eta_floor: float = 0.10, alpha_decay: float = 0.6) -> tuple[float, bool]:
    """Cappe-Moulines gated stochastic approximation update for m-probabilities."""
    if abs(obs_rate - m_hat) >= shock_threshold:
        return _clamp_prob(m_hat), False
    eta = min(1.0, max((max(int(step), 0) + 2) ** (-alpha_decay), eta_floor))
    m_new = (1.0 - eta) * m_hat + eta * obs_rate
    return _clamp_prob(m_new), True


def compute_prior_shift_bits(n_base: int, n_curr: int) -> float:
    """Compute Fellegi-Sunter prior shift in bits: log2(n_base / n_curr) when both > 0."""
    if n_base <= 0 or n_curr <= 0:
        return 0.0
    return math.log2(n_base / n_curr)
