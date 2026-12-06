"""Charts router: Vega-Lite diagnostic charts specifications and catalog."""

from __future__ import annotations

import contextlib
import json
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, HTTPException, Query, status

from fused_engine.api.deps import (
    fetch_records_by_uids,
    find_scored_source,
    get_current_store,
    get_model_version,
    lookup_model_version,
    preferred_uid_from_cfg,
    prob,
    reconcile_link_type,
    verify_token,
)
from fused_engine.api.responses import CustomORJSONResponse
from fused_engine.api.routers.dashboard import has_blind_locked_holdout_round
from fused_engine.cache import cache
from fused_engine.schemas import ChartCatalogItem, ChartResponse, ScorePairRequest
from fused_engine.splink_layer._compat import drop_created_tables, drop_sdfs
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import (
    drop_temp_views,
    prepare_widened_multisource_views,
    score_pair_waterfall_from_settings,
)
from fused_engine.splink_layer.tf import materialize_tf_tables
from fused_engine.splink_layer.training import (
    generate_charts_for_settings,
    generate_splink_completeness_chart,
    generate_splink_match_weights_histogram,
    generate_splink_profile_column_chart,
    generate_tf_adjustment_chart,
    generate_unlinkables_chart,
)
from fused_engine.sqlutil import (
    canonical_source_name,
    count_table_rows,
    project_select_sql,
    resolve_input_tables,
    resolve_link_type,
    resolve_project_seed,
    resolve_unique_id_col,
    table_exists,
)
from fused_engine.storage.models import version_variants
from fused_engine.storage.store import ProjectStore

router = APIRouter(prefix="/charts", tags=["Charts"], dependencies=[Depends(verify_token)])

CHART_CATALOG: list[ChartCatalogItem] = [
    ChartCatalogItem(
        kind="m_u_parameters",
        description="m and u probability estimates per comparison level",
        required_params=["model_version"],
    ),
    ChartCatalogItem(
        kind="match_weights",
        description="Match weight contribution per comparison level",
        required_params=["model_version"],
    ),
    ChartCatalogItem(
        kind="parameter_estimate_comparisons",
        description="Comparison of m and u parameter iterations",
        required_params=["model_version"],
    ),
    ChartCatalogItem(
        kind="em_history",
        description="EM iteration history for match weights, m/u probabilities, and lambda",
        required_params=["model_version"],
    ),
    ChartCatalogItem(
        kind="match_weights_histogram",
        description="Distribution of overall match weights across pairs",
        required_params=["model_version"],
    ),
    ChartCatalogItem(
        kind="tf_adjustment",
        description="Term-frequency adjustments for frequent values",
        required_params=["model_version"],
    ),
    ChartCatalogItem(
        kind="unlinkables",
        description="Proportion of records that cannot be linked at thresholds",
        required_params=["model_version"],
    ),
    ChartCatalogItem(
        kind="completeness", description="Column completeness and null percentages", required_params=["source_name"]
    ),
    ChartCatalogItem(
        kind="profile_column",
        description="Single-column percentile skew and top/bottom value distribution",
        required_params=["source_name", "column"],
    ),
]


def _resolve_chart_model(
    store: ProjectStore, model_version: str | None, *, fail_status: int, fail_detail: str
) -> tuple[str, dict[str, Any]]:
    with store.get_sqlite_session() as session:
        mv = lookup_model_version(session, model_version) if model_version else get_model_version(session, None)
        if mv is None or not mv.settings_json:
            raise HTTPException(status_code=fail_status, detail=fail_detail)
        return mv.version, {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}


def _lookup_src_ci(
    by_key_ci: Mapping[tuple[str, str], dict[str, Any]], src: str, uids: tuple[str, ...]
) -> dict[str, Any] | None:
    canon = canonical_source_name(src)
    for u in uids:
        for k in ((src, u), (canon, u), (f"norm_{canon}", u), (f"src_{canon}", u)):
            if k in by_key_ci:
                return by_key_ci[k]
    return None


def _find_record(  # noqa: C901
    con: Any,
    input_tables: dict[str, str],
    target_uid: str,
    preferred_src: str | None = None,
    *,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, object] | None:  # ponytail: split when next touched
    target_str = str(target_uid)
    active_sources = {
        v
        for alias, tbl in input_tables.items()
        for raw in (alias, tbl)
        if raw
        for s in (str(raw).strip().lower(),)
        for canon in (canonical_source_name(s),)
        for v in (s, canon, f"norm_{canon}", f"src_{canon}")
        if v
    }
    pref_clean = str(preferred_src).strip() if preferred_src is not None else ""
    explicit_src = pref_clean.lower() if (pref_clean and pref_clean.lower() != "default") else None
    if explicit_src is not None and explicit_src not in active_sources:
        return None
    allow_split = resolve_link_type(cfg, len(input_tables)) != "dedupe_only" or explicit_src is not None
    parsed_src: str | None = None
    bare_uid: str | None = None
    if allow_split and ":" in target_str:
        cand_src, cand_uid = target_str.split(":", 1)
        if (cand_low := cand_src.strip().lower()) in active_sources:
            parsed_src, bare_uid = cand_low, cand_uid
    cand_uids = (target_str, bare_uid) if (bare_uid is not None and bare_uid != target_str) else (target_str,)
    by_key, by_uid, _ = fetch_records_by_uids(con, input_tables, list(cand_uids), cfg=cfg)
    by_key_ci: dict[tuple[str, str], dict[str, Any]] = {}
    for (k_src, k_uid), rec in by_key.items():
        k_low = k_src.strip().lower()
        canon_k = canonical_source_name(k_low)
        for sk in (k_low, canon_k, f"norm_{canon_k}", f"src_{canon_k}"):
            by_key_ci.setdefault((sk, k_uid), rec)
    if explicit_src is not None:
        return _lookup_src_ci(by_key_ci, explicit_src, cand_uids)
    for alias in input_tables:
        if (alias, target_str) in by_key:
            return by_key[(alias, target_str)]
    if parsed_src and bare_uid is not None and (hit := _lookup_src_ci(by_key_ci, parsed_src, (bare_uid,))) is not None:
        return hit
    return next((by_uid[u] for u in cand_uids if u in by_uid), None)


def _resolve_source_table(con: Any, input_tables: dict[str, str], source_name: str | None) -> str | None:
    if not source_name:
        return next(iter(input_tables.values()), None)
    if source_name in input_tables:
        return input_tables[source_name]
    if source_name in input_tables.values():
        return source_name
    for cand in (f"norm_{source_name}", f"src_{source_name}", source_name):
        if cand in input_tables.values() or table_exists(con, cand):
            return cand
    return None


def _build_multi_completeness_chart(con: Any, input_tables: dict[str, str], store: ProjectStore) -> dict[str, Any]:
    existing = {disp: tbl for disp, tbl in input_tables.items() if table_exists(con, tbl)}
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No registered source tables found for completeness chart."
        )
    valid_tables = {disp: tbl for disp, tbl in existing.items() if count_table_rows(con, tbl, store) > 0}
    if not valid_tables:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="All registered source tables are empty.")
    try:
        return generate_splink_completeness_chart(
            con, list(valid_tables.values()), display_names=list(valid_tables.keys())
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"Completeness analysis failed: {e}"
        ) from e


def _build_completeness_chart(store: ProjectStore, source_name: str | None) -> dict[str, Any]:
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        cfg = store.read_config()
        src_clean = source_name.strip() if isinstance(source_name, str) else ""
        is_all = not src_clean or src_clean == "__all__"
        eff_cfg = {**cfg, "link_mode": "link_only"} if src_clean == "__all__" else cfg
        input_tables = resolve_input_tables(con, eff_cfg)
        if is_all and len(input_tables) >= 2:
            return _build_multi_completeness_chart(con, input_tables, store)
        tbl_name = _resolve_source_table(con, input_tables, None if is_all else src_clean)
        if not tbl_name or not table_exists(con, tbl_name):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Source table '{src_clean or tbl_name}' not found or not registered for completeness chart."
                if (src_clean or tbl_name)
                else "No source table specified or registered for completeness chart.",
            )
        if count_table_rows(con, tbl_name, store) == 0:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Source table '{tbl_name}' is empty.")
        try:
            return generate_splink_completeness_chart(con, [tbl_name])
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"Completeness analysis failed: {e}"
            ) from e


def _build_profile_column_chart(store: ProjectStore, source_name: str | None, column: str | None) -> dict[str, Any]:
    if not column or not column.strip():
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_PROFILE_COLUMN",
            "Query parameter 'column' is required for profile_column chart.",
            "Select a source column or valid scalar SQL expression to profile.",
        )
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        cfg = store.read_config()
        input_tables = resolve_input_tables(con, cfg)
        src_clean = source_name.strip() if isinstance(source_name, str) and source_name.strip() else None
        tbl_name = _resolve_source_table(con, input_tables, src_clean)
        if not tbl_name or not table_exists(con, tbl_name):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Source table '{src_clean or tbl_name}' not found or not registered for profile_column chart."
                if (src_clean or tbl_name)
                else "No source table specified or registered for profile_column chart.",
            )
        total = count_table_rows(con, tbl_name, store)
        if total == 0:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Source table '{tbl_name}' is empty.")
        try:
            return generate_splink_profile_column_chart(
                con, tbl_name, column, seed=resolve_project_seed(cfg), row_count=total
            )
        except ValueError as e:
            raise prob(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "INVALID_PROFILE_COLUMN",
                f"Invalid profile column or expression '{column.strip()}': {e}",
                "Specify an existing column name or a read-only scalar SQL expression referencing valid columns.",
            ) from e
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"Column profiling failed: {e}"
            ) from e


def _load_persisted_session_chart(
    store: ProjectStore | None, model_version: str | None, kind: str
) -> dict[str, Any] | None:
    if (
        kind != "parameter_estimate_comparisons"
        or store is None
        or getattr(store, "in_memory", True)
        or not model_version
    ):
        return None
    for ver in version_variants(model_version):
        chart_path = store.models_dir / ver / "session_charts.json"
        if chart_path.is_file():
            with contextlib.suppress(Exception):
                payload = json.loads(chart_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and isinstance(
                    spec := payload.get("parameter_estimate_comparisons_chart"), dict
                ):
                    return spec
    return None


_EM_HISTORY_CHART_KEYS = (
    "match_weights_interactive_history_chart",
    "m_u_values_interactive_history_chart",
    "probability_two_random_records_match_iteration_chart",
)


def _collect_em_session_charts(sessions: Any) -> list[dict[str, Any]]:
    if not isinstance(sessions, list):
        return []
    return [
        spec
        for sess in sessions
        if isinstance(sess, dict)
        for key in _EM_HISTORY_CHART_KEYS
        if isinstance(spec := sess.get(key), dict) and spec
    ]


def _load_em_session_charts(store: ProjectStore, mv_version: str) -> list[dict[str, Any]]:
    if getattr(store, "in_memory", True):
        return []
    for ver in version_variants(mv_version):
        chart_path = store.models_dir / ver / "session_charts.json"
        if not chart_path.is_file():
            continue
        with contextlib.suppress(Exception):
            payload = json.loads(chart_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and (charts := _collect_em_session_charts(payload.get("sessions"))):
                return charts
    return []


def _rename_var_refs(node: Any, patterns: list[tuple[re.Pattern[str], str]]) -> Any:
    if isinstance(node, str):
        for pat, new_name in patterns:
            node = pat.sub(new_name, node)
        return node
    if isinstance(node, list):
        return [_rename_var_refs(item, patterns) for item in node]
    if isinstance(node, dict):
        return {k: (v if k == "data" else _rename_var_refs(v, patterns)) for k, v in node.items()}
    return node


def _hoist_child_var_params(child: dict[str, Any], idx: int, hoisted: list[dict[str, Any]]) -> dict[str, Any]:
    raw_params = child.get("params")
    if not isinstance(raw_params, list):
        return child
    kept: list[Any] = []
    patterns: list[tuple[re.Pattern[str], str]] = []
    for p in raw_params:
        if isinstance(p, dict) and "select" not in p and isinstance(pname := p.get("name"), str) and pname:
            new_name = f"{pname}_{idx}"
            p_copy = dict(p)
            p_copy["name"] = new_name
            if isinstance(bind := p_copy.get("bind"), dict) and "name" not in bind:
                p_copy["bind"] = {**bind, "name": new_name}
            hoisted.append(p_copy)
            patterns.append((re.compile(rf"\b{re.escape(pname)}\b"), new_name))
        else:
            kept.append(p)
    if not patterns:
        return child
    updated = {k: v for k, v in child.items() if k != "params"}
    if kept:
        updated["params"] = kept
    return cast("dict[str, Any]", _rename_var_refs(updated, patterns))


def _build_em_history_chart(store: ProjectStore, mv_version: str) -> dict[str, Any]:
    charts = _load_em_session_charts(store, mv_version)
    if not charts:
        raise prob(
            status.HTTP_409_CONFLICT,
            "EM_HISTORY_UNAVAILABLE",
            "No EM iteration history charts available for this model version.",
            "Run EM model training to record iteration history charts.",
        )
    if len(charts) == 1:
        return charts[0]
    schema_url = next(
        (s for c in charts if isinstance(s := c.get("$schema"), str) and s),
        "https://vega.github.io/schema/vega-lite/v5.json",
    )
    hoisted: list[dict[str, Any]] = []
    children = [
        _hoist_child_var_params({k: v for k, v in c.items() if k not in ("$schema", "config")}, idx, hoisted)
        for idx, c in enumerate(charts)
    ]
    spec: dict[str, Any] = {"$schema": schema_url, "vconcat": children}
    if hoisted:
        spec["params"] = hoisted
    return spec


def _build_model_vis_chart(
    kind: str,
    settings_dict: dict[str, Any],
    temp_dir: Path,
    *,
    store: ProjectStore | None = None,
    model_version: str | None = None,
) -> dict[str, Any]:
    if (persisted := _load_persisted_session_chart(store, model_version, kind)) is not None:
        return persisted
    try:
        charts = generate_charts_for_settings(settings_dict, temp_dir=temp_dir)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Failed to generate Vega-Lite spec for '{kind}': {e}",
        ) from e
    if not isinstance(chart_spec := charts.get(f"{kind}_chart"), dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Vega-Lite specification for '{kind}' was not generated.",
        )
    return chart_spec


def _build_histogram_chart(store: ProjectStore, mv_version: str) -> dict[str, Any]:
    if (scored_src := find_scored_source(store, mv_version, fallback_any=False, include_pool=True)) is None:
        raise prob(
            status.HTTP_409_CONFLICT,
            "SCORED_PAIRS_MISSING",
            "No scored pairs found. Run prediction/scoring before requesting match_weights_histogram.",
            "Run Predict & Cluster first to generate scored pairs.",
        )
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        try:
            cnt = con.execute(f"SELECT count(*) FROM {scored_src} WHERE match_weight IS NOT NULL").fetchone()  # noqa: S608
            if not cnt or int(cnt[0]) == 0:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT, detail="Scored pairs contain zero valid match weights."
                )
            is_tbl = not scored_src.lstrip().lower().startswith("read_parquet")
            return generate_splink_match_weights_histogram(
                con, project_select_sql(con, scored_src.strip('"') if is_tbl else scored_src, is_table=is_tbl)
            )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Failed to compute match weights histogram: {e}",
            ) from e


def _list_tf_comparisons(settings_dict: dict[str, Any]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for c in settings_dict.get("comparisons", []):
        if not isinstance(c, dict):
            continue
        comp_col = str(c.get("output_column_name") or c.get("column_name") or "").strip()
        tf_cols = [
            str(tf_val) if isinstance(tf_val, str) and tf_val else comp_col
            for lv in c.get("comparison_levels", ())
            if isinstance(lv, dict)
            and (tf_val := lv.get("tf_adjustment_column") or lv.get("tf_adjustment"))
            and ((isinstance(tf_val, str) and tf_val) or comp_col)
        ]
        if not tf_cols and (c.get("term_frequency_adjustments") or c.get("tf_adjustment_column")) and comp_col:
            tf_cols = [str(c.get("tf_adjustment_column") or comp_col)]
        if tf_cols:
            found.extend((comp_col or tf_c, tf_c) for tf_c in dict.fromkeys(tf_cols))
    return found


def _resolve_tf_column(settings_dict: dict[str, Any], column: str | None = None) -> str:
    if not (tf_pairs := _list_tf_comparisons(settings_dict)):
        raise prob(
            status.HTTP_409_CONFLICT,
            "NO_TF_COMPARISONS",
            "No comparison columns configured for term frequency adjustments.",
            "Enable term frequency adjustments on at least one comparison before requesting the tf_adjustment chart.",
        )
    if not column or not column.strip():
        return tf_pairs[0][0]
    target = column.strip().lower()
    for out_col, tf_col in tf_pairs:
        if target in (out_col.lower(), tf_col.lower()):
            return out_col
    avail = ", ".join(dict.fromkeys(c for pair in tf_pairs for c in pair if c))
    raise prob(
        status.HTTP_409_CONFLICT,
        "TF_COLUMN_NOT_CONFIGURED",
        f"Column '{column.strip()}' does not have term frequency adjustments configured (available: {avail}).",
        "Select a comparison column with term frequency adjustments enabled.",
    )


def _cleanup_linker_chart(con: Any, temp_views: list[str], linker: Any) -> None:
    drop_temp_views(con, temp_views)
    if linker is None:
        return
    with contextlib.suppress(Exception):
        if isinstance(in_dict := getattr(linker, "_input_tables_dict", None), Mapping):
            drop_sdfs(*in_dict.values(), force=True, evict_linker=linker)
        drop_created_tables(con, linker)


def _build_linker_chart(
    store: ProjectStore, settings_dict: dict[str, Any], temp_dir: Path, kind: str, *, column: str | None = None
) -> dict[str, Any]:
    tf_col = _resolve_tf_column(settings_dict, column=column) if kind == "tf_adjustment" else ""
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        cfg = store.read_config()
        if not (input_tables := resolve_input_tables(con, cfg)):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"No input tables found for {kind} chart.")
        eff_lt = resolve_link_type(
            {"link_mode": settings_dict.get("link_type") or cfg.get("link_mode", "dedupe_only")}, len(input_tables)
        )
        use_all = len(input_tables) >= 2 and eff_lt in ("link_only", "link_and_dedupe")
        first_k, first_v = next(iter(input_tables.items()))
        target_tables = (
            ({t: t for t in input_tables.values()} if use_all else {first_v: first_v})
            if kind == "tf_adjustment"
            else (input_tables if use_all else {first_k: first_v})
        )
        eff_uid = (
            str(settings_dict.get("unique_id_column_name") or "").strip()
            or (
                preferred_uid_from_cfg(cfg)
                if use_all
                else resolve_unique_id_col(con, first_v, cfg=cfg, source_name=first_k)
            )
            or "unique_id"
        )
        temp_views: list[str] = []
        linker: Any = None
        try:
            aligned_tables = prepare_widened_multisource_views(con, target_tables, temp_views, cfg=cfg, uid_col=eff_uid)
            linker = create_splink_linker(
                con=con,
                input_tables=aligned_tables,
                settings={**settings_dict, "link_type": eff_lt, "unique_id_column_name": eff_uid},
                temp_dir=temp_dir,
                validate_settings=False,
            )
            with contextlib.suppress(Exception):
                materialize_tf_tables(
                    con,
                    linker,
                    list(aligned_tables.values()),
                    cache_dir=None if store.in_memory else store.cache_dir,
                    register=True,
                )
            return (
                generate_unlinkables_chart(linker, seed=resolve_project_seed(cfg))
                if kind == "unlinkables"
                else generate_tf_adjustment_chart(linker, column=tf_col)
            )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"{kind} chart computation failed: {e}"
            ) from e
        finally:
            _cleanup_linker_chart(con, temp_views, linker)


def _delta_source_names(cfg: Mapping[str, Any]) -> list[str]:
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping) and s.get("incremental_delta")]
    return [ks for s in srcs for k in (s.get("name"), s.get("alias")) if isinstance(k, str) and (ks := k.strip())]


def _with_dedupe_delta_aliases(input_tables: dict[str, str], cfg: Mapping[str, Any]) -> dict[str, str]:
    if "_fuse_dedupe_all" not in input_tables.values():
        return input_tables
    return {**input_tables, **{n: "_fuse_dedupe_all" for n in _delta_source_names(cfg) if n not in input_tables}}


@router.post("/score-pair", response_model=ChartResponse, response_class=CustomORJSONResponse)
def score_pair_chart(req: ScorePairRequest, store: ProjectStore = Depends(get_current_store)) -> ChartResponse:
    with store.get_sqlite_session() as session:
        if has_blind_locked_holdout_round(session):
            raise prob(
                status.HTTP_409_CONFLICT,
                "HOLDOUT_BLIND_LOCKED",
                "Waterfall pair scoring is quarantined while a blind holdout round is in progress.",
                "Complete all clerical labels in the active holdout round to unlock pair weight breakdowns.",
            )
    _, settings_dict = _resolve_chart_model(
        store,
        req.model_version,
        fail_status=status.HTTP_409_CONFLICT,
        fail_detail="No trained ModelVersion with settings found. Train a model before requesting a waterfall chart.",
    )
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        cfg = store.read_config()
        if not (input_tables := resolve_input_tables(con, cfg)):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="No input tables registered in project.")
        input_tables = _with_dedupe_delta_aliases(input_tables, cfg)
        rec_l, rec_r = (
            _find_record(con, input_tables, req.uid_l, req.src_l, cfg=cfg),
            _find_record(con, input_tables, req.uid_r, req.src_r, cfg=cfg),
        )
        if rec_l is None or rec_r is None:
            missing = [
                f"{side} record '{uid}' (source: {src})"
                for side, rec, uid, src in (
                    ("left", rec_l, req.uid_l, req.src_l),
                    ("right", rec_r, req.uid_r, req.src_r),
                )
                if rec is None
            ]
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=f"Record(s) not found: {', '.join(missing)}."
            )
        temp_dir = store.project_dir / "temp" if not store.in_memory else Path(tempfile.gettempdir())
        eff_lt = reconcile_link_type(settings_dict, cfg, len(set(input_tables.values())))
        try:
            spec = score_pair_waterfall_from_settings(
                con=con,
                settings={**settings_dict, "link_type": eff_lt},
                temp_dir=temp_dir,
                record_l=rec_l,
                record_r=rec_r,
                input_tables=input_tables,
                cfg=cfg,
            )
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"Waterfall calculation failed: {e}"
            ) from e
    return ChartResponse(kind="waterfall", spec=spec)


def _build_model_chart_spec(
    store: ProjectStore,
    kind: str,
    mv_version: str,
    settings_dict: dict[str, Any],
    temp_dir: Path,
    *,
    column: str | None,
) -> dict[str, Any]:
    if kind in ("m_u_parameters", "match_weights", "parameter_estimate_comparisons"):
        return _build_model_vis_chart(kind, settings_dict, temp_dir, store=store, model_version=mv_version)
    if kind == "em_history":
        return _build_em_history_chart(store, mv_version)
    if kind == "match_weights_histogram":
        return _build_histogram_chart(store, mv_version)
    return _build_linker_chart(store, settings_dict, temp_dir, kind, column=column)


@router.get("/{kind}", response_model=ChartResponse, response_class=CustomORJSONResponse)
@cache(expire=300, namespace="charts")
def get_chart_spec(
    kind: str,
    model_version: Annotated[str | None, Query()] = None,
    source_name: Annotated[str | None, Query()] = None,
    column: Annotated[str | None, Query()] = None,
    store: ProjectStore = Depends(get_current_store),
) -> ChartResponse:
    known_kinds = {c.kind for c in CHART_CATALOG}
    if kind not in known_kinds:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown chart kind '{kind}'. Available: {sorted(known_kinds)}",
        )
    if kind == "completeness":
        return ChartResponse(kind=kind, spec=_build_completeness_chart(store, source_name))
    if kind == "profile_column":
        return ChartResponse(kind=kind, spec=_build_profile_column_chart(store, source_name, column))
    mv_version, settings_dict = _resolve_chart_model(
        store,
        model_version,
        fail_status=status.HTTP_404_NOT_FOUND,
        fail_detail=f"Model version '{model_version or 'active'}' with trained settings not found.",
    )
    temp_dir = store.project_dir / "temp" if not store.in_memory else Path(tempfile.gettempdir())
    spec = _build_model_chart_spec(store, kind, mv_version, settings_dict, temp_dir, column=column)
    return ChartResponse(kind=kind, spec=spec)
