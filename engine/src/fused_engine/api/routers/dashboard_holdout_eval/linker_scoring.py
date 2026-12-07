"""Holdout label SQL joins, band-key resolution, and unfloored Splink Linker context."""

from __future__ import annotations

import contextlib
import json
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine.api.routers.dashboard_holdout_context import _INT_TYPES, _UNSURE_SCORE_SENTINEL, HoldoutEvalContext
from fused_engine.cache import get_cache_generation
from fused_engine.splink_layer import _compat as _sc
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import drop_temp_views, prepare_widened_multisource_views
from fused_engine.splink_layer.tf import materialize_tf_tables
from fused_engine.splink_layer.training import cutpoint_band_case_sql
from fused_engine.sqlutil import (
    canonical_source_name,
    escape_identifier,
    preferred_uid_from_cfg,
    project_select_sql,
    reconcile_link_type,
    resolve_pair_id_col,
    resolve_unique_id_col,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from splink import Linker

    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore


def _scored_src_where_sql(has_src: bool) -> str:
    if not has_src:
        return ""
    ns = "LOWER(regexp_replace(TRIM({s}), '^(src_|norm_)', '', 'i'))"
    nl = "LOWER(regexp_replace(TRIM({l}), '^(src_|norm_)', '', 'i'))"
    src_eq = f"({ns} IN ('', 'default') OR {nl} IN ('', 'default') OR {ns} = {nl})"
    s_l = "COALESCE(CAST(s.source_dataset_l AS VARCHAR), '')"
    s_r = "COALESCE(CAST(s.source_dataset_r AS VARCHAR), '')"
    return f" WHERE {src_eq.format(s=s_l, l='e.src_l')} AND {src_eq.format(s=s_r, l='e.src_r')}"


def _cast_uid(expr: str, col_type: str) -> str:
    return f"TRY_CAST({expr} AS {col_type})" if col_type in _INT_TYPES else expr


def _holdout_band_col_sql(mw_expr: str, cutpoints: Sequence[float], strict_bands: bool) -> str:
    return (
        "l.band_id"
        if strict_bands
        else f"CASE WHEN l.band_id >= 0 THEN l.band_id ELSE {cutpoint_band_case_sql(mw_expr, cutpoints)} END"
    )


def _build_scored_labels_join_sql(
    con: DuckCon,
    scored_src: str,
    q_tbl: str,
    preferred_uid: str | None,
    *,
    include_band: bool = False,
    include_ids: bool = False,
    cutpoints: Sequence[float] = (),
    strict_bands: bool = False,
) -> str:
    is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
    desc_q = f"DESCRIBE {escape_identifier(scored_src.strip(chr(34)))}" if is_tbl else f"DESCRIBE FROM {scored_src}"
    desc_rows = con.execute(desc_q).fetchall()
    sp_cols = [str(r[0]) for r in desc_rows]
    col_types = {str(r[0]).lower(): str(r[1]).strip().upper() for r in desc_rows}
    ul_col = resolve_pair_id_col(sp_cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    ur_col = resolve_pair_id_col(sp_cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    t_l, t_r = col_types.get(ul_col.lower(), ""), col_types.get(ur_col.lower(), "")
    c_fl, c_fr = _cast_uid("l.uid_l", t_l), _cast_uid("l.uid_r", t_r)
    c_rl, c_rr = _cast_uid("l.uid_r", t_l), _cast_uid("l.uid_l", t_r)
    w_src = _scored_src_where_sql("source_dataset_l" in col_types and "source_dataset_r" in col_types)
    mw_expr = "COALESCE(MAX(CAST(m.match_weight AS DOUBLE)), -999.0::DOUBLE)"
    cte = (
        f"WITH expanded AS ("  # noqa: S608
        f"SELECT l._lbl_id, {c_fl} AS uid_l, {c_fr} AS uid_r, l.src_l, l.src_r FROM {q_tbl} l "
        f"UNION ALL "
        f"SELECT l._lbl_id, {c_rl} AS uid_l, {c_rr} AS uid_r, l.src_r AS src_l, l.src_l AS src_r FROM {q_tbl} l"
        f"), matched AS ("
        f"SELECT e._lbl_id, s.match_weight FROM expanded e INNER JOIN {scored_src} s "
        f"ON s.{escape_identifier(ul_col)} = e.uid_l AND s.{escape_identifier(ur_col)} = e.uid_r{w_src}"
        f") "
    )
    if not include_band:
        id_cols, grp_ids = (
            ("l.uid_l, l.uid_r, l.src_l, l.src_r, ", ", l.uid_l, l.uid_r, l.src_l, l.src_r")
            if include_ids
            else ("", "")
        )
        return (
            f"{cte}SELECT {id_cols}CAST(l.clerical_match_score AS DOUBLE) AS clerical_match_score, "  # noqa: S608
            f"COALESCE(BOOL_OR(m.match_weight IS NOT NULL), FALSE) AS found_by_blocking_rules, {mw_expr} AS match_weight "
            f"FROM {q_tbl} l LEFT JOIN matched m ON l._lbl_id = m._lbl_id GROUP BY l._lbl_id, l.clerical_match_score{grp_ids}"
        )
    band_col = _holdout_band_col_sql(mw_expr, cutpoints, strict_bands)
    return (
        f"{cte}SELECT l.uid_l, l.uid_r, l.src_l, l.src_r, CAST(l.clerical_match_score AS DOUBLE) AS clerical_match_score, "  # noqa: S608
        f"COALESCE(BOOL_OR(m.match_weight IS NOT NULL), FALSE) AS found_by_blocking_rules, {mw_expr} AS match_weight, "
        f"{band_col} AS band_id "
        f"FROM {q_tbl} l LEFT JOIN matched m ON l._lbl_id = m._lbl_id "
        f"GROUP BY l._lbl_id, l.uid_l, l.uid_r, l.src_l, l.src_r, l.clerical_match_score, l.band_id"
    )


def _side_band_candidates(raw_src: str, raw_uid: str, single_src: str | None) -> tuple[list[str], list[str]]:
    s_low = raw_src.strip().lower()
    cs = canonical_source_name(s_low) or "default"
    ss = (single_src or "").strip().lower()
    extra = [ss, f"src_{ss}", f"norm_{ss}"] if ss else []
    srcs = [x for x in dict.fromkeys([cs, "default", *extra, s_low, f"src_{cs}", f"norm_{cs}"]) if x]
    u = raw_uid.strip()
    uids = [u, u.lower()]
    if ":" in u:
        pfx, bare = u.split(":", 1)
        p_low = pfx.strip().lower()
        if p_low in srcs or canonical_source_name(p_low) in srcs:
            uids.extend((bare, bare.lower()))
    return srcs, list(dict.fromkeys(uids))


def _iter_holdout_band_keys(
    sl_list: Sequence[str],
    ul_list: Sequence[str],
    sr_list: Sequence[str],
    ur_list: Sequence[str],
    single_src: str | None,
) -> Iterator[str]:
    for ul in ul_list:
        for ur in ur_list:
            for sl in sl_list:
                for sr in sr_list:
                    yield f"{sl}:::{ul}:::{sr}:::{ur}"
                    yield f"{sr}:::{ur}:::{sl}:::{ul}"
                    yield f"{sl}:{ul}:{sr}:{ur}"
                    yield f"{sr}:{ur}:{sl}:{ul}"
            if single_src is not None:
                yield f"{ul}:{ur}"
                yield f"{ur}:{ul}"


def _lookup_holdout_band(
    pair_band_ci: Mapping[str, int], src_l: str, uid_l: str, src_r: str, uid_r: str, single_src: str | None
) -> int:
    if not pair_band_ci:
        return -1
    sl_list, ul_list = _side_band_candidates(src_l, uid_l, single_src)
    sr_list, ur_list = _side_band_candidates(src_r, uid_r, single_src)
    for cand in _iter_holdout_band_keys(sl_list, ul_list, sr_list, ur_list, single_src):
        if (hit := pair_band_ci.get(cand)) is not None:
            return int(hit)
    return -1


def _build_source_alias_map(target_tables: Mapping[str, str]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for alias, tbl in target_tables.items():
        ca = canonical_source_name(alias, lower=True)
        ct = canonical_source_name(tbl, lower=True)
        for cand in (alias, tbl, ca, ct, f"src_{ca}", f"norm_{ca}", f"src_{ct}", f"norm_{ct}"):
            if cand:
                alias_map.setdefault(cand.lower(), alias)
    if len(target_tables) == 1:
        only = next(iter(target_tables))
        alias_map.setdefault("default", only)
        alias_map.setdefault("", only)
    return alias_map


def _normalize_holdout_side(
    raw_uid: str, raw_src: str, alias_map: Mapping[str, str], fallback_alias: str
) -> tuple[str, str]:
    s_low = raw_src.strip().lower()
    cs = canonical_source_name(s_low)
    mapped_src = alias_map.get(s_low) or alias_map.get(cs, fallback_alias or cs or "default")
    u = raw_uid.strip()
    if ":" in u:
        pfx, bare = u.split(":", 1)
        p_low = pfx.strip().lower()
        if p_low in alias_map or canonical_source_name(p_low) in alias_map or p_low == mapped_src.lower():
            return bare, mapped_src
    return u, mapped_src


def _register_holdout_arrow_table(
    con: DuckCon,
    holdout_ctx: HoldoutEvalContext,
    target_tables: Mapping[str, str],
    eff_uid: str,
    single_src: str | None,
) -> tuple[str, set[str]]:
    alias_map = _build_source_alias_map(target_tables)
    fb_alias = next(iter(target_tables)) if len(target_tables) == 1 else "default"
    recs: list[dict[str, Any]] = []
    endpoint_uids: set[str] = set()
    all_pairs = [
        *holdout_ctx.rows,
        *((u_l, u_r, _UNSURE_SCORE_SENTINEL, s_l, s_r) for u_l, u_r, s_l, s_r in holdout_ctx.unsure_rows),
    ]
    for uid_l, uid_r, score, src_l, src_r in all_pairs:
        ul_norm, sl_norm = _normalize_holdout_side(uid_l, src_l, alias_map, fb_alias)
        ur_norm, sr_norm = _normalize_holdout_side(uid_r, src_r, alias_map, fb_alias)
        endpoint_uids.update((ul_norm, ur_norm))
        band_id = _lookup_holdout_band(holdout_ctx.pair_band_ci, src_l, uid_l, src_r, uid_r, single_src)
        recs.append(
            {
                f"{eff_uid}_l": ul_norm,
                "source_dataset_l": sl_norm,
                f"{eff_uid}_r": ur_norm,
                "source_dataset_r": sr_norm,
                "clerical_match_score": float(score),
                "band_id": int(band_id),
            }
        )
    tbl_name = f"_fuse_ho_lbls_{uuid.uuid4().hex[:8]}"
    schema = pa.schema(
        [
            (f"{eff_uid}_l", pa.string()),
            ("source_dataset_l", pa.string()),
            (f"{eff_uid}_r", pa.string()),
            ("source_dataset_r", pa.string()),
            ("clerical_match_score", pa.float64()),
            ("band_id", pa.int32()),
        ]
    )
    con.register(tbl_name, pa.Table.from_pylist(recs, schema=schema))
    return tbl_name, endpoint_uids


def _ensure_population_tf_lookups(
    con: DuckCon, store: ProjectStore, linker: Linker, aligned_tables: Mapping[str, str], tf_sdfs: list[Any]
) -> None:
    cache_dir = None if store.in_memory else store.cache_dir
    tf_sdfs.extend(materialize_tf_tables(con, linker, aligned_tables, cache_dir=cache_dir))


def _create_subset_endpoint_views(
    con: DuckCon,
    aligned_tables: Mapping[str, str],
    eff_uid: str,
    endpoint_uids: set[str],
    temp_views: list[str],
    ep_tbls: list[str],
) -> dict[str, str]:
    tok = uuid.uuid4().hex[:8]
    ep_tbl = f"_fuse_ho_ep_{tok}"
    con.register(ep_tbl, pa.table({"uid": pa.array(sorted(endpoint_uids), type=pa.string())}))
    ep_tbls.append(ep_tbl)
    q_uid = escape_identifier(eff_uid)
    q_ep = escape_identifier(ep_tbl)
    out: dict[str, str] = {}
    for idx, (alias, tbl) in enumerate(aligned_tables.items()):
        vn = f"_fuse_ho_sub_{idx}_{tok}"
        sel = project_select_sql(con, tbl)
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {escape_identifier(vn)} AS {sel} WHERE CAST({q_uid} AS VARCHAR) IN (SELECT uid FROM {q_ep})"  # noqa: S608
        )
        temp_views.append(vn)
        out[alias] = vn
    return out


@contextlib.contextmanager
def _holdout_linker_and_labels(
    con: DuckCon,
    store: ProjectStore,
    settings_dict: dict[str, Any],
    cfg: Mapping[str, Any],
    input_tables: dict[str, str],
    holdout_ctx: HoldoutEvalContext,
    single_src: str | None,
) -> Iterator[tuple[Linker, str]]:
    eff_lt = reconcile_link_type(settings_dict, cfg, len(input_tables))
    use_all = len(input_tables) >= 2 and eff_lt in ("link_only", "link_and_dedupe")
    first_k, first_v = next(iter(input_tables.items()))
    target_tables = input_tables if use_all else {first_k: first_v}
    cfg_uid = str(settings_dict.get("unique_id_column_name") or "").strip()
    eff_uid = (
        cfg_uid
        or (
            preferred_uid_from_cfg(cfg)
            if use_all
            else resolve_unique_id_col(con, first_v, cfg=cfg, source_name=first_k)
        )
        or "unique_id"
    )
    temp_dir = store.project_dir / "temp" if not store.in_memory else Path(tempfile.gettempdir())
    temp_views: list[str] = []
    ep_tbls: list[str] = []
    tf_sdfs: list[Any] = []
    linker: Linker | None = None
    lbl_tbl: str | None = None
    try:
        aligned_tables = prepare_widened_multisource_views(con, target_tables, temp_views, cfg=cfg, uid_col=eff_uid)
        lbl_tbl, endpoint_uids = _register_holdout_arrow_table(con, holdout_ctx, aligned_tables, eff_uid, single_src)
        subset_tables = _create_subset_endpoint_views(con, aligned_tables, eff_uid, endpoint_uids, temp_views, ep_tbls)
        linker = create_splink_linker(
            con=con,
            input_tables=subset_tables,
            settings={**settings_dict, "link_type": eff_lt, "unique_id_column_name": eff_uid},
            temp_dir=temp_dir,
            validate_settings=False,
        )
        _ensure_population_tf_lookups(con, store, linker, aligned_tables, tf_sdfs)
        yield linker, lbl_tbl
    finally:
        for t in (lbl_tbl, *ep_tbls):
            if t is not None:
                with contextlib.suppress(Exception):
                    con.unregister(t)
        if tf_sdfs:
            _sc.drop_sdfs(*tf_sdfs, force=True)
        if linker is not None:
            _sc.drop_sdfs(
                *(getattr(linker, "_input_tables_dict", None) or {}).values(), force=True, evict_linker=linker
            )
            _sc.drop_created_tables(con, linker)
        drop_temp_views(con, temp_views)


def _holdout_cache_key(
    store: ProjectStore,
    mv: ModelVersion | None,
    clean_settings: Mapping[str, Any],
    input_tables: Mapping[str, str],
    eff_lt: str,
    holdout_ctx: HoldoutEvalContext,
    *,
    active_bhash: str = "",
) -> tuple[Any, ...]:
    proj_tok = str(store.project_dir.resolve()) if not store.in_memory else f"mem:{id(store)}"
    settings_sig = json.dumps(clean_settings, sort_keys=True, default=str)
    return (
        get_cache_generation(),
        proj_tok,
        mv.version if mv else "",
        active_bhash,
        eff_lt,
        tuple(sorted(input_tables.items())),
        settings_sig,
        holdout_ctx.round_id or holdout_ctx.label_set_id,
        tuple(holdout_ctx.cutpoints),
        bool(holdout_ctx.band_populations),
        tuple(holdout_ctx.rows),
        tuple(holdout_ctx.unsure_rows),
        tuple(sorted(holdout_ctx.pair_band_ci.items())),
    )
