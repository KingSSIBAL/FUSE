"""Libraries router: synonym dictionaries, project/global overlays, and CSV import/export."""

from __future__ import annotations

import contextlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from fused_engine.api.deps import get_current_store, prob, verify_token
from fused_engine.cache import invalidate_cache_sync
from fused_engine.errors import FuseProblemError
from fused_engine.libraries import SynonymStore, resolve_library_export_path
from fused_engine.schemas import SynonymCreateRequest, SynonymEntry, SynonymListResponse
from fused_engine.schemas.ingest_projects import LibraryCsvImportResponse
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from fused_engine.storage.models import Synonym

router = APIRouter(prefix="/libraries", tags=["Libraries"], dependencies=[Depends(verify_token)])


def _to_entry(syn: Synonym) -> SynonymEntry:
    ca, ua = getattr(syn, "created_at", None), getattr(syn, "updated_at", None)
    scope: Literal["project", "global"] = "global" if syn.scope == "global" else "project"
    return SynonymEntry(
        id=syn.id,
        category=syn.category,
        term=syn.term,
        canonical=syn.canonical,
        variants=syn.variants_json or [],
        scope=scope,
        created_at=ca.isoformat() if ca is not None else None,
        updated_at=ua.isoformat() if ua is not None else None,
    )


def _invalidate_normalize(store: ProjectStore, reason: str) -> None:
    with contextlib.suppress(Exception):
        store.invalidate_normalization_artifacts(reason=reason)
    for ns in ("tables", "charts"):
        invalidate_cache_sync(ns)


def _query_synonyms(store: ProjectStore, **kw: Any) -> tuple[list[Synonym], int]:
    syn_store = SynonymStore(store)
    items, total = syn_store.list_synonyms(**kw)
    if (
        total == 0
        and kw.get("scope") != "project"
        and (not (kw.get("category") or kw.get("scope") or kw.get("search")) or not syn_store.get_categories())
    ):
        syn_store.seed_default_libraries()
        items, total = syn_store.list_synonyms(**kw)
    return list(items), int(total)


@router.get("/synonyms", response_model=SynonymListResponse)
def list_synonyms(
    category: Annotated[str | None, Query(description="Filter by category")] = None,
    scope: Annotated[str | None, Query(description="Filter by scope ('global' or 'project')")] = None,
    query: Annotated[str | None, Query(description="Search term or canonical")] = None,
    offset: Annotated[int, Query(ge=0, le=2_147_483_647)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 50,
    store: ProjectStore = Depends(get_current_store),
) -> SynonymListResponse:
    if scope is not None and scope not in ("project", "global"):
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_SYNONYM_SCOPE",
            f"Invalid synonym scope '{scope}'.",
            "Specify scope as 'project' or 'global', or omit it to list all scopes.",
        )
    items, total = _query_synonyms(store, category=category, scope=scope, search=query, offset=offset, limit=limit)
    return SynonymListResponse(items=[_to_entry(i) for i in items], total=total, offset=offset, limit=limit)


@router.post("/synonyms", response_model=SynonymEntry, status_code=status.HTTP_201_CREATED)
def create_synonym(req: SynonymCreateRequest, store: ProjectStore = Depends(get_current_store)) -> SynonymEntry:
    cat, term, canon = req.category.strip(), req.term.strip(), req.canonical.strip()
    if not cat or not term or not canon:
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_SYNONYM",
            "Synonym category, term, and canonical value must be non-empty.",
            "Provide non-blank values for category, term, and canonical.",
        )
    syn = SynonymStore(store).create_synonym(
        category=cat, term=term, canonical=canon, variants=req.variants, scope=req.scope
    )
    _invalidate_normalize(store, "Synonym created")
    return _to_entry(syn)


@router.delete("/synonyms/{synonym_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_synonym(synonym_id: str, store: ProjectStore = Depends(get_current_store)) -> None:
    if not SynonymStore(store).delete_synonym(synonym_id):
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "SYNONYM_NOT_FOUND",
            f"Synonym '{synonym_id}' not found",
            "Provide a valid existing synonym ID.",
        )
    _invalidate_normalize(store, "Synonym deleted")


@router.post("/import-csv", response_model=LibraryCsvImportResponse)
def import_library_csv(
    file_path: Annotated[str, Query(description="Path to CSV file containing library terms")],
    category: Annotated[str, Query(description="Category for imported synonyms")] = "general",
    store: ProjectStore = Depends(get_current_store),
) -> LibraryCsvImportResponse:
    if not (cat := category.strip()):
        raise prob(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_SYNONYM",
            "Synonym category must be non-empty.",
            "Provide a non-blank category for imported synonyms.",
        )
    try:
        imported = SynonymStore(store).import_csv(file_path, category=cat)
    except (HTTPException, FuseProblemError):
        raise
    except Exception as exc:
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "LIBRARY_CSV_PARSE_ERROR",
            f"Failed to parse library CSV: {exc}",
            "Ensure the CSV file exists, is UTF-8 encoded, and contains valid synonym columns.",
        ) from exc
    _invalidate_normalize(store, "Library CSV imported")
    return LibraryCsvImportResponse(status="imported", category=cat, count=imported)


@router.get("/export-csv")
def export_library_csv(
    category: Annotated[str | None, Query(description="Optional category filter")] = None,
    destination_path: Annotated[str | None, Query(description="Optional target file path")] = None,
    store: ProjectStore = Depends(get_current_store),
) -> Response:
    dest = resolve_library_export_path(destination_path, store) if destination_path else None
    syn_store = SynonymStore(store)
    result = syn_store.export_library_to_csv(destination_path=dest, category=category, unconstrained_export=True)
    if isinstance(result, Path):
        return Response(
            content=json.dumps({"status": "exported", "path": str(result), "count": syn_store.last_export_count}),
            media_type="application/json",
        )
    safe_cat = re.sub(r"[^A-Za-z0-9._-]", "_", category or "all")
    return Response(
        content=result,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="library_{safe_cat}.csv"'},
    )
