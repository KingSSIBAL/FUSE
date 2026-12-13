"""Property-based OpenAPI 3.1 contract fuzzing, stateful workflows, and preset schema tests."""

from __future__ import annotations

import copy
import itertools
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import hypothesis
import pytest
import schemathesis
from httpx import ASGITransport, AsyncClient

from fused_engine.api.deps import get_optional_store, set_active_store
from fused_engine.app import create_app
from fused_engine.cache import invalidate_cache_sync
from fused_engine.jobs.manager import job_manager
from fused_engine.schemas import ProblemDetails
from fused_engine.storage.store import ProjectStore
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Generator

    from fastapi import FastAPI
    from schemathesis.specs.openapi.schemas import OpenApiSchema

pytestmark = pytest.mark.contract

_FUZZ_TOKEN = "contract-fuzz-secret-token"
_LOOPBACK_HOST_HEADERS: dict[str, str] = {"Host": "127.0.0.1"}
_AUTH_HEADERS: dict[str, str] = {"Authorization": f"Bearer {_FUZZ_TOKEN}", "Host": "127.0.0.1"}
_JAIL_COUNTER = itertools.count(1)
_BUNDLED_PRESET_IDS: tuple[str, ...] = (
    "fake_1000",
    "febrl3",
    "febrl3_link_and_dedupe",
    "febrl4",
    "historical_50k",
    "transactions_origin_destination",
)
_HTTP_METHODS: frozenset[str] = frozenset({"get", "post", "put", "delete", "patch", "options", "head"})
_SANDBOX_STATE: dict[str, Path] = {}


def _overlay_rfc9457_and_stream_contracts(raw_spec: dict[str, Any]) -> dict[str, Any]:
    """Attach RFC 9457 ProblemDetails 4xx schemas and CSV attachment media type without mutating openapi.json."""
    spec = copy.deepcopy(raw_spec)
    problem_schema = ProblemDetails.model_json_schema(ref_template="#/components/schemas/{model}")
    nested_defs = problem_schema.pop("$defs", {})
    schemas = spec.setdefault("components", {}).setdefault("schemas", {})
    schemas.update(nested_defs)
    schemas["ProblemDetails"] = problem_schema
    problem_response = {
        "description": "RFC 9457 Problem Details",
        "content": {"application/problem+json": {"schema": {"$ref": "#/components/schemas/ProblemDetails"}}},
    }
    for path_key, path_item in spec.get("paths", {}).items():
        if not isinstance(path_item, dict):
            continue
        for method, operation in path_item.items():
            if method.lower() not in _HTTP_METHODS or not isinstance(operation, dict):
                continue
            responses = operation.setdefault("responses", {})
            responses["4XX"] = copy.deepcopy(problem_response)
            if "422" in responses:
                responses["422"] = copy.deepcopy(problem_response)
            if path_key == "/api/v1/libraries/export-csv" and method.lower() == "get":
                ok_content = responses.setdefault("200", {}).setdefault("content", {})
                ok_content.setdefault("text/csv", {"schema": {"type": "string"}})
    return spec


def _build_contract_schema(app: FastAPI) -> OpenApiSchema:
    """Create a Schemathesis OpenAPI 3.1 schema bound to the ASGI app with strict response validation."""
    spec = _overlay_rfc9457_and_stream_contracts(app.openapi())
    loaded = schemathesis.openapi.from_dict(spec)
    loaded.app = app
    # Exclude request-heuristic/hidden-alias checks while keeping all status, Content-Type, JSON schema, auth, and 5xx checks active.
    loaded.config.checks.update(
        excluded_check_names=[
            "positive_data_acceptance",
            "negative_data_rejection",
            "unsupported_method",
            "allow_header_conformance",
        ]
    )
    return loaded


_fuzz_app = create_app(defer_warmup=False)
full_schema = _build_contract_schema(_fuzz_app)
schema = (
    full_schema.exclude(path="/api/v1/system/shutdown")
    .exclude(path="/api/v1/projects/datasets/{dataset_id}/load")
    .exclude(path="/api/v1/jobs/events")
)


def _close_active_store() -> None:
    if job_manager._worker_thread is not None and job_manager._worker_thread.is_alive():
        job_manager.shutdown()
    if (active := get_optional_store()) is not None:
        active.close()
    set_active_store(None)
    invalidate_cache_sync()


def _require_sandbox() -> Path:
    sandbox = _SANDBOX_STATE.get("root")
    assert sandbox is not None, "fuzz_sandbox fixture must initialize _SANDBOX_STATE['root']"
    return sandbox


@pytest.fixture(scope="module", autouse=True)
def fuzz_sandbox(tmp_path_factory: pytest.TempPathFactory) -> Generator[Path, None, None]:
    sandbox = tmp_path_factory.mktemp("openapi_fuzz").resolve()
    for sub in ("cwd", "appdata", "base_project"):
        (sandbox / sub).mkdir(parents=True, exist_ok=True)
    _SANDBOX_STATE["root"] = sandbox
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FUSED_TOKEN", _FUZZ_TOKEN)
        mp.setenv("FUSED_DATA_DIR", str(sandbox / "appdata"))
        mp.chdir(sandbox / "cwd")
        base_store = ProjectStore(sandbox / "base_project")
        base_store.initialize_layout("Contract Fuzz Base")
        set_active_store(base_store)
        try:
            yield sandbox
        finally:
            _close_active_store()
            base_store.close()
            _SANDBOX_STATE.pop("root", None)


@pytest.fixture(autouse=True)
def ensure_isolated_active_store(fuzz_sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    monkeypatch.chdir(fuzz_sandbox / "cwd")
    if get_optional_store() is None:
        fallback_dir = fuzz_sandbox / f"restored_proj_{next(_JAIL_COUNTER)}"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        restored = ProjectStore(fallback_dir)
        restored.initialize_layout("Restored Fuzz Project")
        set_active_store(restored)
    yield
    if job_manager._worker_thread is not None and job_manager._worker_thread.is_alive():
        job_manager.shutdown()


def _jail_single_value(key: str, val: Any, sandbox: Path) -> Any:
    if not isinstance(val, str) or not val.strip():
        return _jail_escaped_paths(val, sandbox)
    if not any(tok in key.lower() for tok in ("path", "dir", "file")):
        return val
    try:
        resolved = Path(val).resolve()
    except (OSError, ValueError):
        return val
    if resolved.is_relative_to(sandbox):
        return val
    target_name = resolved.name or "target"
    return str(sandbox / "jailed" / f"p_{next(_JAIL_COUNTER)}" / target_name)


def _jail_escaped_paths(payload: Any, sandbox: Path) -> Any:
    if isinstance(payload, dict):
        return {key: _jail_single_value(str(key), val, sandbox) for key, val in payload.items()}
    if isinstance(payload, list):
        return [_jail_escaped_paths(item, sandbox) for item in payload]
    return payload


def _is_negative_auth_case(case: schemathesis.Case[Any]) -> bool:
    meta = case.meta
    if meta is None:
        return False
    param = getattr(meta.phase.data, "parameter", None)
    return isinstance(param, str) and param.lower() == "authorization"


def _prepare_case(case: schemathesis.Case[Any], sandbox: Path) -> dict[str, str]:
    if isinstance(case.body, (dict, list)):
        case.body = _jail_escaped_paths(case.body, sandbox)
    if isinstance(case.query, dict):
        case.query = _jail_escaped_paths(case.query, sandbox)
    if isinstance(case.path_parameters, dict):
        case.path_parameters = _jail_escaped_paths(case.path_parameters, sandbox)
    if _is_negative_auth_case(case):
        if case.headers is not None:
            case.headers.pop("Authorization", None)
            case.headers.pop("authorization", None)
            case.headers["Host"] = "127.0.0.1"
        return dict(_LOOPBACK_HOST_HEADERS)
    if case.headers is not None:
        case.headers["Authorization"] = _AUTH_HEADERS["Authorization"]
        case.headers["Host"] = "127.0.0.1"
    case._has_explicit_auth = True
    return dict(_AUTH_HEADERS)


def _extract_content_type(raw_ct: Any) -> str:
    if isinstance(raw_ct, list) and raw_ct:
        return str(raw_ct[0])
    return str(raw_ct or "")


def _assert_rfc9457_problem_details(status_code: int, content_type: str, body_json: Any, ctx: str) -> None:
    assert content_type.startswith("application/problem+json"), (
        f"Expected application/problem+json on {status_code} ({ctx}), got {content_type!r}"
    )
    assert isinstance(body_json, dict), f"ProblemDetails body must be a JSON object ({ctx})"
    for field in ("title", "remediation", "request_id"):
        value = body_json.get(field)
        assert isinstance(value, str), f"Expected string {field} on {status_code} ({ctx}): {body_json}"
        assert value.strip(), f"Expected non-empty {field} on {status_code} ({ctx}): {body_json}"


def _verify_contract_response(case: schemathesis.Case[Any], response: Any, call_headers: dict[str, str] | None) -> None:
    ctx = f"{case.method} {case.path}"
    assert response.status_code < 500, f"Unhandled 5xx ({response.status_code}) on {ctx}: {response.text[:500]}"
    if response.status_code >= 400:
        ct_str = _extract_content_type(response.headers.get("content-type", ""))
        _assert_rfc9457_problem_details(response.status_code, ct_str, response.json(), ctx)
    eff_headers = None if _is_negative_auth_case(case) else call_headers
    transport_kw = {"headers": eff_headers} if eff_headers is not None else None
    case.validate_response(response, headers=eff_headers, transport_kwargs=transport_kw)


_HYP_PROFILE = os.environ.get("HYPOTHESIS_PROFILE", "").strip().lower()
_FUZZ_EXAMPLES = capped_examples(25 if _HYP_PROFILE == "nightly" else 10)


@schema.parametrize()
@hypothesis.settings(max_examples=_FUZZ_EXAMPLES, deadline=None)
def test_openapi_contract_fuzz(case: schemathesis.Case[Any]) -> None:
    # Arrange
    sandbox = _require_sandbox()
    call_headers = _prepare_case(case, sandbox)

    # Act
    response = case.call(headers=call_headers)

    # Assert
    _verify_contract_response(case, response, call_headers)


def _workflow_setup(machine: Any) -> None:
    sandbox = _require_sandbox()
    _close_active_store()
    run_dir = sandbox / f"wf_proj_{next(_JAIL_COUNTER)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_store = ProjectStore(run_dir)
    run_store.initialize_layout("Stateful Workflow Project")
    set_active_store(run_store)
    machine._ephemeral_run_dir = run_dir


def _workflow_before_call(_machine: Any, case: schemathesis.Case[Any]) -> None:
    sandbox = _require_sandbox()
    _prepare_case(case, sandbox)


def _workflow_get_call_kwargs(_machine: Any, case: schemathesis.Case[Any]) -> dict[str, Any]:
    if _is_negative_auth_case(case):
        return {"headers": dict(_LOOPBACK_HOST_HEADERS)}
    return {"headers": dict(_AUTH_HEADERS)}


def _workflow_validate_response(
    _machine: Any, response: Any, case: schemathesis.Case[Any], additional_checks: Any = None, **kwargs: Any
) -> None:
    ctx = f"stateful {case.method} {case.path}"
    assert response.status_code < 500, f"Unhandled 5xx ({response.status_code}) on {ctx}: {response.text[:500]}"
    if response.status_code >= 400:
        ct_str = _extract_content_type(response.headers.get("content-type", ""))
        _assert_rfc9457_problem_details(response.status_code, ct_str, response.json(), ctx)
    call_headers = None if _is_negative_auth_case(case) else dict(_AUTH_HEADERS)
    transport_kw = {"headers": call_headers} if call_headers is not None else None
    case.validate_response(
        response, additional_checks=additional_checks, headers=call_headers, transport_kwargs=transport_kw
    )


def _workflow_teardown(machine: Any) -> None:
    _close_active_store()
    run_dir = getattr(machine, "_ephemeral_run_dir", None)
    if isinstance(run_dir, Path):
        shutil.rmtree(run_dir, ignore_errors=True)


APIWorkflow: Any = schema.as_state_machine()
APIWorkflow.setup = _workflow_setup
APIWorkflow.before_call = _workflow_before_call
APIWorkflow.get_call_kwargs = _workflow_get_call_kwargs
APIWorkflow.validate_response = _workflow_validate_response
APIWorkflow.teardown = _workflow_teardown

_WORKFLOW_CAP = 100 if _HYP_PROFILE == "nightly" else (50 if os.environ.get("CI", "").strip().lower() == "true" else 25)
_WORKFLOW_EXAMPLES = capped_examples(_WORKFLOW_CAP)
TestAPIWorkflow: Any = APIWorkflow.TestCase
TestAPIWorkflow.settings = hypothesis.settings(max_examples=_WORKFLOW_EXAMPLES, stateful_step_count=6, deadline=None)


@pytest.mark.parametrize("dataset_id", list(_BUNDLED_PRESET_IDS))
def test_load_bundled_dataset_preset_contract(dataset_id: str, fuzz_sandbox: Path) -> None:
    # Arrange
    target_dir = fuzz_sandbox / f"preset_contract_{dataset_id}_{next(_JAIL_COUNTER)}"
    operation = full_schema["/api/v1/projects/datasets/{dataset_id}/load"]["POST"]
    case = operation.Case(
        path_parameters={"dataset_id": dataset_id},
        body={"create_or_switch": True, "path": str(target_dir)},
        headers=dict(_AUTH_HEADERS),
    )
    case._has_explicit_auth = True

    try:
        # Act
        response = case.call(headers=dict(_AUTH_HEADERS))

        # Assert
        assert response.status_code == 200
        case.validate_response(response, headers=dict(_AUTH_HEADERS), transport_kwargs={"headers": dict(_AUTH_HEADERS)})
        payload = response.json()
        assert payload["status"] == "loaded"
        assert payload["dataset"] == dataset_id
        assert payload["preset_applied"] is True
        assert payload["row_count"] > 0
        assert len(payload["sources"]) >= 1
    finally:
        _close_active_store()
        shutil.rmtree(target_dir, ignore_errors=True)


@pytest.mark.asyncio
async def test_sse_unauthenticated_returns_rfc9457_401() -> None:
    # Arrange
    sse_path = "/api/v1/jobs/events"
    transport = ASGITransport(app=_fuzz_app, raise_app_exceptions=False)

    # Act
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as sse_client:
        response = await sse_client.get(sse_path, params={"limit": 0})

    # Assert
    assert response.status_code == 401
    _assert_rfc9457_problem_details(
        response.status_code,
        response.headers.get("content-type", ""),
        response.json(),
        f"unauthenticated GET {sse_path}",
    )


@pytest.mark.asyncio
async def test_sse_authenticated_streams_event_stream() -> None:
    # Arrange
    sse_path = "/api/v1/jobs/events"
    transport = ASGITransport(app=_fuzz_app, raise_app_exceptions=False)

    # Act
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as sse_client:
        response = await sse_client.get(sse_path, params={"limit": 0}, headers=_AUTH_HEADERS)

    # Assert
    assert response.status_code == 200
    assert response.headers.get("content-type", "").startswith("text/event-stream")
