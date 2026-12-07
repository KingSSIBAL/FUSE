"""Charts router: Vega-Lite diagnostic charts specifications and catalog."""

from __future__ import annotations

import contextlib
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status

from fused_engine.api.deps import get_current_store, get_model_version, lookup_model_version, prob, verify_token
from fused_engine.api.responses import CustomORJSONResponse
from fused_engine.api.routers.charts.builders import (
    _build_completeness_chart,
    _build_em_history_chart,
    _build_histogram_chart,
    _build_model_vis_chart,
    _build_profile_column_chart,
    _cleanup_linker_chart,
    _find_record,
    _resolve_tf_column,
)
from fused_engine.api.routers.dashboard import has_blind_locked_holdout_round
from fused_engine.cache import cache
from fused_engine.schemas import ChartCatalogItem, ChartResponse, ScorePairRequest
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.slt_scoring import prepare_widened_multisource_views, score_pair_waterfall_from_settings
from fused_engine.splink_layer.tf import materialize_tf_tables
from fused_engine.splink_layer.training import generate_tf_adjustment_chart, generate_unlinkables_chart
from fused_engine.sqlutil import (
    preferred_uid_from_cfg,
    reconcile_link_type,
    resolve_input_tables,
    resolve_link_type,
    resolve_project_seed,
    resolve_unique_id_col,
)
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
