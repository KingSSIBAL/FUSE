"""Core RFC 9457 Problem Details exception classes for FUSE Engine (S-10)."""

from __future__ import annotations

import http
from typing import Any

from fastapi import HTTPException

_DEFAULT_REMEDIATION_BY_STATUS: dict[int, tuple[str, str]] = {
    400: ("FUSE_BAD_REQUEST", "Check the request parameters and try again."),
    401: ("FUSE_UNAUTHORIZED", "Provide a valid Bearer FUSED_TOKEN in the Authorization header."),
    403: ("FUSE_FORBIDDEN", "Ensure the SQL query or operation is read-only and permitted."),
    404: ("FUSE_NOT_FOUND", "Verify the requested resource identifier exists in the active project."),
    405: ("METHOD_NOT_ALLOWED", "Check the HTTP method used for this endpoint."),
    409: ("FUSE_CONFLICT", "Wait for running background jobs or close any other locking instance."),
    422: ("FUSE_VALIDATION_ERROR", "Fix the invalid fields in the request payload or settings."),
    500: ("FUSE_INTERNAL_ERROR", "Inspect logs/fused_engine.log or restart the engine if the issue persists."),
    503: ("SERVICE_UNAVAILABLE", "Wait for engine initialization to complete and try again."),
    507: ("DISK_FULL", "Free disk space on the project or temporary drive and retry."),
}
_EQ = ("equi-join", "equijoin", "blocking_no_equi_join", "equality anchor")
_DETAIL_RULES: tuple[tuple[set[int] | None, str, tuple[str, ...], str, str], ...] = (
    ({409}, "no project open", (), "PROJECT_NOT_OPEN", "Create or open a project first."),
    ({409}, "lock", (), "PROJECT_LOCKED", "Close the other FUSE process locking this project."),
    (None, "traversal", (), "PATH_TRAVERSAL_DETECTED", "Provide a path within permitted boundaries."),
    (None, "", ("legacy excel", ".xls"), "LEGACY_EXCEL_FORMAT", "Convert .xls files to .xlsx or CSV."),
    (None, "unsupported", ("format", "extension"), "UNSUPPORTED_FORMAT", "Use .csv, .tsv, .parquet, or .xlsx."),
    ({404}, "", ("source", "dataset"), "SOURCE_NOT_FOUND", "Ingest or verify the source name first."),
    ({404}, "column", (), "COLUMN_NOT_FOUND", "Verify the column exists in the profiled source."),
    ({404}, "profil", ("progress",), "PROFILE_IN_PROGRESS", "Wait for the profiling job to finish."),
    ({404}, "profil", (), "PROFILE_NOT_FOUND", "Submit a profiling job via POST /api/v1/profile first."),
    ({400, 422}, "identifier", (), "INVALID_IDENTIFIER", "Use alphanumeric characters and underscores."),
    ({400, 422}, "", _EQ, "BLOCKING_NO_EQUI_JOIN", "Add at least one equality anchor (l.col = r.col)."),
)


def default_code_and_remediation(status_code: int, detail: str = "") -> tuple[str, str]:
    low = detail.lower()
    for cs, req, any_of, code, rem in _DETAIL_RULES:
        if (cs is None or status_code in cs) and req in low and (not any_of or any(k in low for k in any_of)):
            return code, rem
    return _DEFAULT_REMEDIATION_BY_STATUS.get(status_code, ("FUSE_ERROR", "Check parameters and retry."))


class FuseProblemError(HTTPException):
    def __init__(
        self,
        status_code: int,
        detail: str,
        *,
        title: str | None = None,
        code: str | None = None,
        remediation: str | None = None,
        problem_type: str | None = None,
        context: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=detail, headers=headers)
        dc, dr = default_code_and_remediation(status_code, detail)
        self.code, self.remediation = code or dc, remediation or dr
        try:
            self.title = title if title is not None else http.HTTPStatus(status_code).phrase
        except ValueError:
            self.title = "HTTP Error"
        slug = self.code.lower().replace("_", "-")
        self.problem_type = problem_type or f"https://fuse.local/problems/{slug}"
        self.context = context or {}
