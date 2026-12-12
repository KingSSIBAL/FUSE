"""Splink 5 incremental scoring driver and TF lookup registration."""

from __future__ import annotations

import contextlib
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import (
    _META_RECORD_COLS,
    _bare_from_qualified,
    _ci_get,
    _configured_source_uid_map,
    _configured_uid_cols,
    _discover_existing_entity_tables,
    _effective_source_canon_map,
    _extract_uid,
    _lower_pfx,
    _qualify_uid,
    _table_exists,
)
from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import drop_temp_views

from .edge_index import (
    _collect_explicit_rescored_links,
    _lookup_existing_scored_edges,
    _record_needs_splink_scoring,
    _record_scored_sdf_edges,
)
from .prior_and_settings import _prepare_linker_settings, _run_prior_only_incremental_predict
from .views import _build_existing_splink_views, _build_new_splink_view, _load_incremental_model_settings

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import duckdb

    from fused_engine.storage.store import ProjectStore


_BATCH_SCORE_DEFAULT_TMW: float = -8.0


def _create_inc_tf_temp_table(
    con: duckdb.DuckDBPyConnection,
    ex_views: Mapping[str, str],
    col: str,
    tf_view: str,
    tmp_tf: str,
    *,
    extra_views: Sequence[str] = (),
) -> bool:
    all_views = [*ex_views.values(), *extra_views]
    sources = [v for v in all_views if col.lower() in {c.lower() for c in su.describe_cols(con, v)}]
    if not sources:
        return False
    qc = su.escape_identifier(col)
    union_q = " UNION ALL ".join(f"SELECT {qc} FROM {su.escape_identifier(v)}" for v in sources)  # noqa: S608
    tf_sql = f"SELECT {qc}, CAST(COUNT(*) AS DOUBLE) / NULLIF(CAST(SUM(COUNT(*)) OVER () AS DOUBLE), 0.0) AS {su.escape_identifier(tf_view)} FROM ({union_q}) WHERE {qc} IS NOT NULL GROUP BY {qc}"  # noqa: S608
    con.execute(f"CREATE OR REPLACE TEMP TABLE {su.escape_identifier(tmp_tf)} AS {tf_sql}")
    return True


def _view_has_novel_tf_values(con: duckdb.DuckDBPyConnection, new_view: str | None, tf_tbl: str, col: str) -> bool:
    if not new_view or not _table_exists(con, new_view) or not _table_exists(con, tf_tbl):
        return False
    if col.lower() not in {c.lower() for c in su.describe_cols(con, new_view)}:
        return False
    qc = su.escape_identifier(col)
    row = con.execute(
        f"SELECT 1 FROM {su.escape_identifier(new_view)} nv "  # noqa: S608
        f"WHERE nv.{qc} IS NOT NULL AND NOT EXISTS ("
        f"SELECT 1 FROM {su.escape_identifier(tf_tbl)} tf WHERE tf.{qc} = nv.{qc}) LIMIT 1"
    ).fetchone()
    return row is not None


def _ensure_incremental_tf_lookups(
    con: duckdb.DuckDBPyConnection,
    linker: Any,
    ex_views: Mapping[str, str],
    tf_sdfs: list[Any],
    temp_tf_tbls: list[str],
    *,
    new_view: str | None = None,
) -> None:
    from fused_engine.cluster import incremental as _inc_mod

    create_tf_fn = getattr(_inc_mod, "_create_inc_tf_temp_table", _create_inc_tf_temp_table)
    extra = (new_view,) if new_view else ()
    for raw_col in _c.linker_tf_column_names(linker):
        col = su.unquote_identifier(raw_col)
        if not su.SAFE_IDENTIFIER_REGEX.match(col):
            continue
        tf_view = f"tf_{col}"
        tmp_tf = f"_fused_inc_tf_{col}"
        if _table_exists(con, tf_view) and not _view_has_novel_tf_values(con, new_view, tf_view, col):
            tf_sdfs.append(_c.register_linker_tf_lookup(linker, con, tf_view, col))
        elif _table_exists(con, tmp_tf) and not _view_has_novel_tf_values(con, new_view, tmp_tf, col):
            tf_sdfs.append(_c.register_linker_tf_lookup(linker, con, tmp_tf, col))
        elif (ex_views or extra) and create_tf_fn(con, ex_views, col, tf_view, tmp_tf, extra_views=extra):
            temp_tf_tbls.append(tmp_tf)
            tf_sdfs.append(_c.register_linker_tf_lookup(linker, con, tmp_tf, col))


def _run_splink_predict_calls(
    linker: Any, ex_views: Mapping[str, str], new_sdf: Any, n_unscored: int, threshold_weight: float | None
) -> tuple[Any, Any]:
    eff_lnk = _c.clone_linker_with_settings(
        linker, retain_matching_columns=False, retain_intermediate_calculation_columns=False
    )
    ex_sdfs = list((getattr(eff_lnk, "_input_tables_dict", None) or {}).values()) if ex_views else []
    if not _c.linker_has_comparisons(eff_lnk):
        return _run_prior_only_incremental_predict(eff_lnk, ex_sdfs, new_sdf, n_unscored, threshold_weight)
    within_sdf: Any = None
    between_sdf: Any = None
    if n_unscored >= 2:
        within_sdf = eff_lnk.inference.predict_within(
            new_sdf, threshold_match_weight=threshold_weight, warning_mode="never"
        )
    if ex_sdfs:
        ex_arg: Any = ex_sdfs[0] if len(ex_sdfs) == 1 else ex_sdfs
        between_sdf = eff_lnk.inference.predict_between(
            ex_arg, new_sdf, threshold_match_weight=threshold_weight, warning_mode="never"
        )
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
    keep_subthreshold: bool = False,
    edge_idx: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> list[tuple[str, str, str, str, str, str, float, float]]:
    persisted_rows: list[tuple[str, str, str, str, str, str, float, float]] = []
    if not unscored or (not ent_tbls and len(unscored) < 2):
        return persisted_rows
    eff_idx = edge_idx if edge_idx is not None else {}
    tok = uuid.uuid4().hex[:8]
    loaded = _load_incremental_model_settings(store, cfg, model_version)
    uid_col = str((loaded or {}).get("unique_id_column_name") or "unique_id")
    temp_views, temp_tf_tbls, tf_sdfs, created_new_tbls, created_ex_tbls = (
        list[str](),
        list[str](),
        list[Any](),
        list[str](),
        list[str](),
    )
    raw_new_name: str | None = None
    linker: Any = None
    new_sdf: Any = None
    within_sdf: Any = None
    between_sdf: Any = None
    try:
        ex_views, union_cols, created_ex, created_ex_tbls = _build_existing_splink_views(
            con, store, ent_tbls, cfg, src_canon_map, is_ms=is_ms, uid_col=uid_col, tok=tok
        )
        temp_views.extend(created_ex)
        new_view, raw_new_name, q_to_raw, union_cols, created_new_tbls = _build_new_splink_view(
            con,
            unscored,
            union_cols,
            store=store,
            cfg=cfg,
            uid_col=uid_col,
            eff_uid_cols=uid_cols,
            src_uid_map=src_uid_map,
            src_canon_map=src_canon_map,
            is_ms=is_ms,
            tok=tok,
        )
        temp_views.append(new_view)
        if (
            settings := _prepare_linker_settings(
                loaded, union_cols, unscored, cfg, is_ms=is_ms, n_ex=len(ex_views), uid_col=uid_col
            )
        ) is None:
            return persisted_rows
        s_link_only = settings.get("link_type") == "link_only"
        temp_dir = (
            store.temp_dir
            if (store is not None and not getattr(store, "in_memory", True))
            else Path(tempfile.gettempdir())
        )
        linker = create_splink_linker(
            con, ex_views or {"delta": new_view}, settings, temp_dir=temp_dir, validate_settings=False
        )
        _ensure_incremental_tf_lookups(con, linker, ex_views, tf_sdfs, temp_tf_tbls, new_view=new_view)
        new_sdf = linker._db_api.register(
            con.table(new_view), table_name=f"__splink__inc_new_{tok}", dataset_display_name="delta"
        )
        # Match batch predict.py default truncation floor (-8.0) so drift distributions share identical support.
        score_thr: float | None = None if keep_subthreshold else min(float(threshold_weight), _BATCH_SCORE_DEFAULT_TMW)
        within_sdf, between_sdf = _run_splink_predict_calls(linker, ex_views, new_sdf, len(unscored), score_thr)
        if evaluated_raw_out is not None:
            evaluated_raw_out.update(q_to_raw.values())
        def_src = next(iter(ex_views), "default")
        _record_scored_sdf_edges(
            con,
            between_sdf,
            uid_col=uid_col,
            is_ms=is_ms,
            is_link_only=s_link_only,
            src_canon_map=src_canon_map,
            q_to_raw=q_to_raw,
            edges_by_uid=edges_by_uid,
            within=False,
            persisted_rows=persisted_rows,
            default_src=def_src,
            edge_idx=eff_idx,
        )
        _record_scored_sdf_edges(
            con,
            within_sdf,
            uid_col=uid_col,
            is_ms=is_ms,
            is_link_only=s_link_only,
            src_canon_map=src_canon_map,
            q_to_raw=q_to_raw,
            edges_by_uid=edges_by_uid,
            within=True,
            persisted_rows=persisted_rows,
            default_src="delta",
            edge_idx=eff_idx,
        )
    finally:
        _c.drop_sdfs(within_sdf, between_sdf, new_sdf, *tf_sdfs, force=True, evict_linker=linker)
        if linker is not None:
            _c.drop_sdfs(*(getattr(linker, "_input_tables_dict", None) or {}).values(), force=True, evict_linker=linker)
            _c.drop_created_tables(con, linker)
        drop_temp_views(con, temp_views)
        drop_tbls = (
            (*created_new_tbls, *created_ex_tbls)
            if keep_tf_tables
            else (*temp_tf_tbls, *created_new_tbls, *created_ex_tbls)
        )
        for t in drop_tbls:
            su.drop_rel(con, t)
        if raw_new_name is not None:
            with contextlib.suppress(Exception):
                con.unregister(raw_new_name)
    return persisted_rows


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
    keep_subthreshold: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    del clusters_table
    edges_by_uid: dict[str, list[dict[str, Any]]] = {}
    edge_idx: dict[str, dict[str, dict[str, Any]]] = {}
    eff_cfg = (
        cfg
        if cfg is not None
        else (store.read_config() if (store is not None and hasattr(store, "read_config")) else None)
    )
    eff_uid_cols = tuple(uid_cols) if uid_cols else _configured_uid_cols(eff_cfg)
    src_uid_map, src_canon_map = _configured_source_uid_map(eff_cfg), _effective_source_canon_map(con, store, eff_cfg)
    if force_rescore:
        _collect_explicit_rescored_links(
            new_records,
            eff_uid_cols,
            src_uid_map,
            src_canon_map,
            is_ms=is_ms,
            scored_rows_out=scored_rows_out,
            rescored_uids_out=rescored_uids_out,
        )
    key_pairs = [
        (u_s, _qualify_uid(u_s, _ci_get(r, "source_dataset"), is_ms, src_canon_map))
        for r in new_records
        if not isinstance(r.get("candidate_links"), list)
        and (u := _extract_uid(r, eff_uid_cols, source_uid_map=src_uid_map, source_canon_map=src_canon_map)) is not None
        for u_s in (str(u),)
    ]
    if not key_pairs:
        return edges_by_uid
    use_cmp = is_ms or bool(src_canon_map)
    query_cmp = list(
        dict.fromkeys(
            (_lower_pfx(q_u, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else q_u) for _, q_u in key_pairs
        )
    )
    cmp_to_raw = {
        (_lower_pfx(q_u, is_ms=is_ms, source_canon_map=src_canon_map) if use_cmp else q_u): r_u
        for r_u, q_u in key_pairs
    }
    if not force_rescore:
        _lookup_existing_scored_edges(
            con,
            existing_edges_table,
            query_cmp,
            cmp_to_raw,
            eff_uid_cols,
            src_canon_map,
            is_ms=is_ms,
            edges_by_uid=edges_by_uid,
            edge_idx=edge_idx,
        )
    skip_cols = _META_RECORD_COLS | {u.lower() for u in eff_uid_cols}
    unscored = [
        r
        for r in new_records
        if _record_needs_splink_scoring(
            r, eff_uid_cols, src_uid_map, src_canon_map, edges_by_uid, skip_cols, force_rescore=force_rescore
        )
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
            keep_subthreshold=keep_subthreshold,
            edge_idx=edge_idx,
        )
        if scored_rows_out is not None:
            scored_rows_out.extend(scored_rows)
        if force_rescore and rescored_uids_out is not None and evaluated_raw:
            rescored_uids_out.extend(
                (
                    q_u,
                    _bare_from_qualified(q_u, "", r_u, is_ms=False)
                    if not is_ms
                    else (q_u.split(":", 1)[1] if ":" in q_u else r_u),
                )
                for r_u, q_u in key_pairs
                if r_u in evaluated_raw
            )
    if force_rescore and (
        missing_cmp := [
            c for c, raw_u in cmp_to_raw.items() if raw_u not in edges_by_uid and raw_u not in evaluated_raw
        ]
    ):
        _lookup_existing_scored_edges(
            con,
            existing_edges_table,
            missing_cmp,
            cmp_to_raw,
            eff_uid_cols,
            src_canon_map,
            is_ms=is_ms,
            edges_by_uid=edges_by_uid,
            edge_idx=edge_idx,
        )
    return edges_by_uid
