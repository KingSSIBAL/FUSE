"""Projects router coordinator assembling lifecycle and query/dataset submodules."""

from __future__ import annotations

from fastapi import APIRouter

from fused_engine.api.routers.projects_crud import VALID_LINK_MODES as VALID_LINK_MODES
from fused_engine.api.routers.projects_crud import close_project as close_project
from fused_engine.api.routers.projects_crud import create_project as create_project
from fused_engine.api.routers.projects_crud import get_project_config as get_project_config
from fused_engine.api.routers.projects_crud import get_project_stages as get_project_stages
from fused_engine.api.routers.projects_crud import get_project_status as get_project_status
from fused_engine.api.routers.projects_crud import list_recent_projects as list_recent_projects
from fused_engine.api.routers.projects_crud import open_project as open_project
from fused_engine.api.routers.projects_crud import router as _crud_router
from fused_engine.api.routers.projects_crud import update_project_settings as update_project_settings
from fused_engine.api.routers.projects_query import SORTED_OFFSET_CAP as SORTED_OFFSET_CAP
from fused_engine.api.routers.projects_query import execute_query as execute_query
from fused_engine.api.routers.projects_query import get_table_schema as get_table_schema
from fused_engine.api.routers.projects_query import list_project_datasets as list_project_datasets
from fused_engine.api.routers.projects_query import list_tables as list_tables
from fused_engine.api.routers.projects_query import load_project_dataset as load_project_dataset
from fused_engine.api.routers.projects_query import query_grid as query_grid
from fused_engine.api.routers.projects_query import router as _query_router

router = APIRouter()
for _sub in (_crud_router, _query_router):
    router.include_router(_sub)

__all__ = [
    "SORTED_OFFSET_CAP",
    "VALID_LINK_MODES",
    "close_project",
    "create_project",
    "execute_query",
    "get_project_config",
    "get_project_stages",
    "get_project_status",
    "get_table_schema",
    "list_project_datasets",
    "list_recent_projects",
    "list_tables",
    "load_project_dataset",
    "open_project",
    "query_grid",
    "router",
    "update_project_settings",
]
