"""Outputs router coordinator assembling export, cluster, and bridge submodules."""

from __future__ import annotations

from fastapi import APIRouter

from fused_engine.api.routers.outputs_bridges import (
    _apply_bridge_resolution_to_clusters as _apply_bridge_resolution_to_clusters,
)
from fused_engine.api.routers.outputs_bridges import list_bridge_items as list_bridge_items
from fused_engine.api.routers.outputs_bridges import resolve_bridge as resolve_bridge
from fused_engine.api.routers.outputs_bridges import router as _bridges_router
from fused_engine.api.routers.outputs_clusters import get_cluster_detail as get_cluster_detail
from fused_engine.api.routers.outputs_clusters import list_clusters as list_clusters
from fused_engine.api.routers.outputs_clusters import list_tombstones as list_tombstones
from fused_engine.api.routers.outputs_clusters import router as _clusters_router
from fused_engine.api.routers.outputs_export import _DeltaSourceStage as _DeltaSourceStage
from fused_engine.api.routers.outputs_export import _execute_incremental_job as _execute_incremental_job
from fused_engine.api.routers.outputs_export import get_model_package as get_model_package
from fused_engine.api.routers.outputs_export import open_delta_relation as open_delta_relation
from fused_engine.api.routers.outputs_export import router as _export_router
from fused_engine.api.routers.outputs_export import submit_excel_export as submit_excel_export
from fused_engine.api.routers.outputs_export import submit_export as submit_export
from fused_engine.api.routers.outputs_export import submit_incremental_match as submit_incremental_match
from fused_engine.export import execute_clusters_export_job as execute_clusters_export_job

router = APIRouter()
for _sub in (_export_router, _clusters_router, _bridges_router):
    router.include_router(_sub)

__all__ = [
    "execute_clusters_export_job",
    "get_cluster_detail",
    "get_model_package",
    "list_bridge_items",
    "list_clusters",
    "list_tombstones",
    "open_delta_relation",
    "resolve_bridge",
    "router",
    "submit_excel_export",
    "submit_export",
    "submit_incremental_match",
]
