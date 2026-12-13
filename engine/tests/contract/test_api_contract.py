"""Cross-boundary contracts: OpenAPI parity, RFC 9457, CORS, SSE, ORJSON, sidecar, pins, SBOM, and SLT CSP."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import datetime as dt
import decimal
import hashlib
import importlib.util
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from cyclonedx.schema import SchemaVersion
from cyclonedx.validation.json import JsonStrictValidator
from httpx import AsyncClient
from sqlalchemy import text

from fused_engine import __version__
from fused_engine.__main__ import build_parser, parse_host, parse_port
from fused_engine.api.deps import set_active_store
from fused_engine.api.export_openapi import export_openapi
from fused_engine.api.responses import CustomORJSONResponse, custom_orjson_default
from fused_engine.app import create_app
from fused_engine.cache import fused_key_builder, invalidate_cache_sync
from fused_engine.jobs.manager import JobManager
from fused_engine.schemas import ComparisonPaletteResponse
from fused_engine.sqlutil import escape_identifier
from fused_engine.storage.models import Job
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from collections.abc import Generator

    from fused_engine.jobs.manager import JobContext

pytestmark = pytest.mark.contract

ROOT = Path(__file__).resolve().parents[3]
_JS_UNSAFE_INT = (1 << 53) + 42
_BUNDLED_PARQUET_SPECS: tuple[tuple[str, int, str], ...] = (
    ("fake_1000.parquet", 1000, "cluster"),
    ("fake_1000_labels.parquet", 3176, "clerical_match_score"),
    ("historical_50k.parquet", 50578, "cluster"),
    ("febrl3.parquet", 5000, "given_name"),
    ("febrl4a.parquet", 5000, "rec_id"),
    ("febrl4b.parquet", 5000, "rec_id"),
    ("transactions_origin.parquet", 45326, "amount"),
    ("transactions_destination.parquet", 45326, "amount"),
)
_SEED_LIBRARY_CSVS: tuple[str, ...] = ("company_legal_forms.csv", "person_given_names.csv", "address_terms.csv")
_PIN_METADATA_KEYS: frozenset[str] = frozenset(
    {"encoding", "compression", "compression_level", "row_group_size", "version", "platform"}
)


def _build_sidecar_env(extra_env: dict[str, str] | None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        env.update(extra_env)
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    existing_py_path = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_py_path}" if existing_py_path else src_dir
    return env


def _start_stdout_reader(proc: subprocess.Popen[str], lines: list[str], line_queue: queue.Queue[str]) -> None:
    def _pump() -> None:
        if proc.stdout is None:
            return
        for raw_line in iter(proc.stdout.readline, ""):
            lines.append(raw_line)
            line_queue.put(raw_line)

    reader = threading.Thread(target=_pump, daemon=True)
    reader.start()


def _await_fused_ready(
    proc: subprocess.Popen[str], line_queue: queue.Queue[str], timeout_s: float = 15.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    handshake: dict[str, Any] = {}
    while time.monotonic() < deadline and not handshake:
        with contextlib.suppress(queue.Empty):
            line = line_queue.get(timeout=0.2).strip()
            if line.startswith("FUSED_READY "):
                handshake = json.loads(line[12:])
        if proc.poll() is not None and line_queue.empty():
            break
    assert handshake, f"Sidecar exited before emitting FUSED_READY: exit={proc.poll()}"
    return handshake


def _terminate_sidecar(proc: subprocess.Popen[str]) -> None:
    with contextlib.suppress(Exception):
        if proc.poll() is None:
            if sys.platform == "win32":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.terminate()
            proc.wait(timeout=5)
    with contextlib.suppress(Exception):
        proc.kill()
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            with contextlib.suppress(Exception):
                stream.close()


@contextlib.contextmanager
def spawn_sidecar(
    args: list[str], *, extra_env: dict[str, str] | None = None
) -> Generator[tuple[dict[str, Any], list[str]], None, None]:
    env = _build_sidecar_env(extra_env)
    creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "fused_engine", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        env=env,
        creationflags=creation_flags,
    )
    lines: list[str] = []
    line_queue: queue.Queue[str] = queue.Queue()
    _start_stdout_reader(proc, lines, line_queue)
    try:
        handshake = _await_fused_ready(proc, line_queue)
        yield handshake, lines
    finally:
        _terminate_sidecar(proc)


def test_openapi_export_matches_committed_spec(tmp_path: Path) -> None:
    # Arrange
    exported_path = tmp_path / "openapi.json"
    committed_path = ROOT / "openapi.json"

    # Act
    export_openapi(exported_path)
    live_openapi = json.loads(exported_path.read_text(encoding="utf-8"))
    committed_openapi = json.loads(committed_path.read_text(encoding="utf-8"))

    # Assert
    assert live_openapi == committed_openapi


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/health", "/api/v1/health"])
async def test_health_endpoints_allow_unauthenticated_access(
    endpoint: str, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    monkeypatch.setenv("FUSED_TOKEN", "tok-health-guard")

    # Act
    response = await client.get(endpoint)

    # Assert
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_bearer_auth_rfc9457_challenge_and_valid_token_contract(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    endpoint = "/api/v1/projects/config"
    monkeypatch.setenv("FUSED_TOKEN", "tok-abc")

    # Act
    missing_resp = await client.get(endpoint, headers={"Authorization": ""})
    invalid_resp = await client.get(endpoint, headers={"Authorization": "Bearer wrong-token"})
    valid_resp = await client.get(endpoint, headers={"Authorization": "Bearer tok-abc"})
    monkeypatch.delenv("FUSED_TOKEN", raising=False)
    unset_resp = await client.get(endpoint, headers={"Authorization": "Bearer tok-abc"})

    # Assert
    assert missing_resp.status_code == 401
    assert missing_resp.headers.get("www-authenticate") == "Bearer"
    assert "application/problem+json" in missing_resp.headers.get("content-type", "")
    missing_body = missing_resp.json()
    assert missing_body["type"] == "about:blank"
    assert missing_body["instance"] == endpoint
    assert isinstance(missing_body["remediation"], str)
    assert invalid_resp.status_code == 401
    assert unset_resp.status_code == 401
    assert unset_resp.headers.get("www-authenticate") == "Bearer"
    assert valid_resp.status_code == 200
    assert "name" in valid_resp.json()


@pytest.mark.asyncio
async def test_readonly_sql_violation_maps_to_rfc9457_403(client: AsyncClient) -> None:
    # Arrange
    macro = {
        "id": "m1",
        "name": "Bad SQL",
        "input_column": "first_name",
        "output_column": "first_name_clean",
        "steps": [{"type": "custom_sql", "params": {"sql_expression": "{col}; DROP TABLE x"}}],
    }

    # Act
    response = await client.post("/api/v1/normalize/macros/preview", json={"macro": macro, "sample_values": ["Alice"]})
    body = response.json()

    # Assert
    assert response.status_code == 403
    assert "application/problem+json" in response.headers.get("content-type", "")
    assert body["status"] == 403
    assert body["code"] == "SQL_READ_ONLY_VIOLATION"
    assert "read-only SELECT" in body["remediation"]


@pytest.mark.asyncio
async def test_validation_and_not_found_routes_emit_rfc9457_problem_json(client: AsyncClient) -> None:
    # Arrange & Act
    invalid_create = await client.post("/api/v1/projects/create", json={"bad": 1})
    missing_route = await client.get("/api/v1/nonexistent")
    missing_job = await client.get("/api/v1/jobs/fake-id")
    missing_cancel = await client.post("/api/v1/jobs/fake-id/cancel")

    # Assert
    assert invalid_create.status_code == 422
    assert "application/problem+json" in invalid_create.headers.get("content-type", "")
    assert missing_route.status_code == 404
    assert "application/problem+json" in missing_route.headers.get("content-type", "")
    assert missing_job.status_code == 404
    assert missing_cancel.status_code == 404


@pytest.mark.asyncio
async def test_unhandled_duckdb_failure_returns_masked_rfc9457_500(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
        existing = con.execute(
            "SELECT table_name, table_type FROM information_schema.tables WHERE table_schema = 'main' AND table_name LIKE 'clusters%'"
        ).fetchall()
        for tbl_name, tbl_type in existing:
            kind = "VIEW" if tbl_type == "VIEW" else "TABLE"
            con.execute(f"DROP {kind} IF EXISTS {escape_identifier(str(tbl_name))}")
        con.execute(
            "CREATE VIEW clusters AS SELECT '1' AS cluster_id, '1' AS unique_id, CAST('not_an_int' AS INTEGER) AS err"
        )

    try:
        # Act
        response = await client.get("/api/v1/outputs/clusters/1")
        body = response.json()

        # Assert
        assert response.status_code == 500
        assert "application/problem+json" in response.headers.get("content-type", "")
        assert body["status"] == 500
        assert "Traceback" not in body["detail"]
        assert isinstance(body["remediation"], str)
        assert isinstance(body["request_id"], str)
    finally:
        with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
            con.execute("DROP VIEW IF EXISTS clusters")


@pytest.mark.asyncio
async def test_cors_preflight_allows_tauri_localhost_origin(client: AsyncClient) -> None:
    # Arrange
    headers = {"Origin": "tauri://localhost", "Access-Control-Request-Method": "GET"}

    # Act
    response = await client.options("/api/v1/projects/status", headers=headers)

    # Assert
    assert response.headers.get("access-control-allow-origin") == "tauri://localhost"


@pytest.mark.asyncio
async def test_cors_preflight_enforces_configured_frontend_port(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange: prod mode blocks dev localhost origins, /docs, /openapi.json, and non-loopback Host headers
    monkeypatch.delenv("FUSE_DEV_MODE", raising=False)
    monkeypatch.setenv("FUSED_FRONTEND_PORT", "5193")
    prod_transport = httpx.ASGITransport(app=create_app())
    async with AsyncClient(transport=prod_transport, base_url="http://127.0.0.1") as prod_client:
        prod_dev_origin = await prod_client.options(
            "/api/v1/health", headers={"Origin": "http://127.0.0.1:5193", "Access-Control-Request-Method": "GET"}
        )
        prod_docs = await prod_client.get("/docs")
        prod_openapi = await prod_client.get("/openapi.json")
        evil_host = await prod_client.get("/api/v1/health", headers={"Host": "evil.example:8000"})

    assert prod_dev_origin.headers.get("access-control-allow-origin") is None
    assert prod_docs.status_code == 404
    assert prod_openapi.status_code == 404
    assert evil_host.status_code == 400
    assert evil_host.json()["code"] == "INVALID_HOST_HEADER"

    # Act: FUSE_DEV_MODE=1 enables configured frontend port and OpenAPI docs
    monkeypatch.setenv("FUSE_DEV_MODE", "1")
    dev_transport = httpx.ASGITransport(app=create_app())
    async with AsyncClient(transport=dev_transport, base_url="http://127.0.0.1") as port_client:
        allowed = await port_client.options(
            "/api/v1/health", headers={"Origin": "http://127.0.0.1:5193", "Access-Control-Request-Method": "GET"}
        )
        blocked = await port_client.options(
            "/api/v1/health", headers={"Origin": "http://127.0.0.1:5999", "Access-Control-Request-Method": "GET"}
        )
        dev_docs = await port_client.get("/docs")
        dev_openapi = await port_client.get("/openapi.json")

    # Assert
    assert allowed.headers.get("access-control-allow-origin") == "http://127.0.0.1:5193"
    assert blocked.headers.get("access-control-allow-origin") is None
    assert dev_docs.status_code == 200
    assert dev_openapi.status_code == 200


@pytest.mark.asyncio
async def test_sse_endpoint_emits_event_stream_content_type(client: AsyncClient) -> None:
    # Arrange
    headers = {"Accept": "text/event-stream"}

    # Act
    response = await client.get("/api/v1/jobs/events?limit=0", headers=headers)

    # Assert
    assert response.status_code == 200
    assert "text/event-stream" in response.headers.get("content-type", "")


def test_orjson_response_sanitizes_nan_inf_oversized_ints_and_custom_types() -> None:
    # Arrange
    renderer = CustomORJSONResponse(content=None)
    sample_uuid = uuid.uuid4()
    palette = ComparisonPaletteResponse(comparisons=[], levels=[])
    payload: dict[Any, Any] = {
        "nan": float("nan"),
        "inf": float("inf"),
        "ninf": float("-inf"),
        "ok": 42.5,
        "nested": [1.0, float("nan"), {"x": float("inf")}],
        sample_uuid: "uuid-key",
        7: "int-key",
        "big_int": _JS_UNSAFE_INT,
        "path": Path("a/b"),
        "dec": decimal.Decimal("12.5"),
        "dec_nan": decimal.Decimal("NaN"),
        "ts": dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
        "set_val": {"a"},
        "fset_val": frozenset([1]),
        "raw_bytes": b"ok_\xff",
        "arrow_scalar": pa.scalar(19),
        "model": palette,
    }

    # Act
    rendered_text = renderer.render(payload).decode("utf-8")
    decoded = json.loads(rendered_text)

    # Assert
    assert "NaN" not in rendered_text
    assert "Infinity" not in rendered_text
    assert decoded["nan"] is None
    assert decoded["inf"] is None
    assert decoded["ninf"] is None
    assert decoded["dec_nan"] is None
    assert decoded["nested"] == [1.0, None, {"x": None}]
    assert decoded[str(sample_uuid)] == "uuid-key"
    assert decoded["7"] == "int-key"
    assert decoded["big_int"] == str(_JS_UNSAFE_INT)
    assert decoded["arrow_scalar"] == 19
    with pytest.raises(TypeError, match="not JSON serializable"):
        custom_orjson_default(object())


@pytest.mark.asyncio
async def test_http_grid_query_coerces_duckdb_nan_and_inf_to_null(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as cur:
        cur.execute("CREATE TABLE t_nan AS SELECT CAST('nan' AS DOUBLE) AS n, CAST('inf' AS DOUBLE) AS i")

    # Act
    response = await client.post("/api/v1/grid/query", json={"table_name": "t_nan"})
    first_row = response.json()["rows"][0]

    # Assert
    assert response.status_code == 200
    assert first_row["n"] is None
    assert first_row["i"] is None


@pytest.mark.asyncio
async def test_fastapi_cache_headers_and_namespace_invalidation(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    cache_header = "x-fastapi-cache"
    chart_url = "/api/v1/charts/completeness?source_name=ch_ns"
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as cur:
        cur.execute("CREATE TABLE src_ch_ns (unique_id INT, val VARCHAR)")
        cur.execute("INSERT INTO src_ch_ns VALUES (1, 'ok')")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "ch_ns"}]})
    with temp_project_store.get_sqlite_session() as session:
        session.execute(text("CREATE TABLE sq_t (id INT)"))
        session.commit()

    # Act
    duck_first = await client.get("/api/v1/tables?backend=duckdb")
    duck_second = await client.get("/api/v1/tables?backend=duckdb")
    sqlite_first = await client.get("/api/v1/tables?backend=sqlite")
    charts_first = await client.get(chart_url)
    invalidate_cache_sync("tables")
    charts_after_tables_inv = await client.get(chart_url)
    tables_after_tables_inv = await client.get("/api/v1/tables?backend=duckdb")

    # Assert
    assert duck_first.headers.get(cache_header) == "MISS"
    assert duck_second.headers.get(cache_header) == "HIT"
    assert sqlite_first.headers.get(cache_header) == "MISS"
    assert charts_first.headers.get(cache_header) == "MISS"
    assert charts_after_tables_inv.headers.get(cache_header) == "HIT"
    assert tables_after_tables_inv.headers.get(cache_header) == "MISS"


@pytest.mark.asyncio
async def test_cache_key_store_isolation_and_job_completion_invalidation(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    # Arrange
    cache_header = "x-fastapi-cache"
    second_store = ProjectStore(tmp_path / "p2")
    second_store.initialize_layout("P2")
    try:
        key_a = fused_key_builder(lambda store: 1, namespace="tables", args=(), kwargs={"store": temp_project_store})
        key_b = fused_key_builder(lambda store: 1, namespace="tables", args=(), kwargs={"store": second_store})
        await client.get("/api/v1/tables?backend=duckdb")
        set_active_store(second_store)
        switched_resp = await client.get("/api/v1/tables?backend=duckdb")
        assert key_a != key_b
        assert key_a.startswith("tables:")
        assert switched_resp.headers.get(cache_header) == "MISS"
    finally:
        second_store.close()
        set_active_store(temp_project_store)

    await client.get("/api/v1/tables")
    manager = JobManager()

    def _create_import_table(ctx: JobContext) -> None:
        ctx.store.get_duckdb_connection().execute("CREATE TABLE imp_t (x INT)")

    try:
        # Act
        job_id = manager.submit_job(temp_project_store, kind="import", params={}, runner=_create_import_table)

        def _wait_done() -> bool:
            with manager._condition:
                return manager._condition.wait_for(
                    lambda: (
                        job_id not in manager._job_stores
                        and (manager._active_ctx is None or manager._active_ctx.job_id != job_id)
                    ),
                    timeout=5.0,
                )

        finished = await asyncio.to_thread(_wait_done)
        post_job_resp = await client.get("/api/v1/tables")

        # Assert
        assert finished is True
        with temp_project_store.get_sqlite_session() as session:
            job_row = session.get(Job, job_id)
        assert job_row is not None
        assert job_row.status == "done"
        assert post_job_resp.headers.get(cache_header) == "MISS"
    finally:
        manager.shutdown()


def test_cli_parser_and_version_flag_contract() -> None:
    # Arrange
    parser = build_parser()

    # Act
    default_args = parser.parse_args([])
    custom_args = parser.parse_args(["--port", "9123", "--host", "localhost"])
    version_proc = subprocess.run(
        [sys.executable, "-m", "fused_engine", "--version"], capture_output=True, text=True, check=False
    )

    # Assert
    assert default_args.port == 0
    assert default_args.host == "127.0.0.1"
    assert custom_args.port == 9123
    assert custom_args.host == "localhost"
    assert parse_host("[::1]") == "::1"
    for bad_cli in (
        ["--port", "-1"],
        ["--port", "70000"],
        ["--port", "bad"],
        ["--token", "s"],
        ["--host", "0.0.0.0"],
        ["--host", "192.168.1.5"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_cli)
    with pytest.raises(argparse.ArgumentTypeError, match="integer"):
        parse_port("abc")
    with pytest.raises(argparse.ArgumentTypeError, match="loopback"):
        parse_host("0.0.0.0")
    assert version_proc.returncode == 0
    assert __version__ in version_proc.stdout


def test_sidecar_fused_ready_handshake_and_http_auth_contract() -> None:
    # Arrange & Act
    with spawn_sidecar(["--port", "0"], extra_env={"FUSED_TOKEN": "t9"}) as (handshake, lines):
        base_url = f"http://127.0.0.1:{handshake['port']}/api/v1"
        health_resp = httpx.get(f"{base_url}/health", timeout=5.0)
        unauth_info = httpx.get(f"{base_url}/system/info", timeout=5.0)
        auth_info = httpx.get(f"{base_url}/system/info", headers={"Authorization": "Bearer t9"}, timeout=5.0)

        # Assert
        assert handshake["version"] == __version__
        assert int(handshake["port"]) > 0
        assert int(handshake["pid"]) > 0
        assert len(lines) == 1
        assert lines[0].startswith("FUSED_READY ")
        assert health_resp.status_code == 200
        assert unauth_info.status_code == 401
        assert auth_info.status_code == 200


@pytest.mark.parametrize(("filename", "expected_rows", "required_col"), list(_BUNDLED_PARQUET_SPECS))
def test_bundled_parquet_dataset_schema_and_row_count(filename: str, expected_rows: int, required_col: str) -> None:
    # Arrange
    parquet_path = ROOT / "resources" / "datasets" / filename

    # Act
    parquet_file = pq.ParquetFile(parquet_path)

    # Assert
    assert parquet_file.metadata.num_rows == expected_rows
    assert required_col in parquet_file.schema.names


@pytest.mark.parametrize("filename", list(_SEED_LIBRARY_CSVS))
def test_bundled_seed_library_csv_variants_contract(filename: str) -> None:
    # Arrange
    csv_path = ROOT / "resources" / "libraries" / "seed" / filename

    # Act
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    # Assert
    assert len(rows) > 0
    parsed_variants = json.loads(rows[0]["variants"])
    assert isinstance(parsed_variants, list)


def _matches_pinned_sha256(rel_path: str, raw_bytes: bytes, expected_sha: str) -> bool:
    # Text pins are over git's canonical LF blob bytes, so a CRLF (autocrlf) checkout still verifies.
    canonical = raw_bytes.replace(b"\r\n", b"\n") if rel_path.endswith(".csv") else raw_bytes
    return hashlib.sha256(canonical).hexdigest() == expected_sha


def test_supply_chain_pins_toml_sha256_digests() -> None:
    # Arrange
    pins_path = ROOT / "tools" / "pins.toml"
    pins = tomllib.loads(pins_path.read_text(encoding="utf-8"))

    # Act & Assert
    for section in ("duckdb_extensions", "labelling_tool", "datasets", "libraries"):
        for rel_path, expected_sha in pins[section].items():
            if rel_path in _PIN_METADATA_KEYS:
                continue
            raw_bytes = (ROOT / rel_path).read_bytes()
            assert _matches_pinned_sha256(rel_path, raw_bytes, expected_sha), f"SHA-256 mismatch for {rel_path}"


def test_tauri_desktop_csp_capabilities_and_manifest_contracts() -> None:
    # Arrange
    tauri_dir = ROOT / "apps" / "desktop" / "src-tauri"

    # Act
    tauri_conf = json.loads((tauri_dir / "tauri.conf.json").read_text(encoding="utf-8"))
    default_caps = json.loads((tauri_dir / "capabilities" / "default.json").read_text(encoding="utf-8"))
    manifest_xml = (tauri_dir / "windows-app-manifest.xml").read_text(encoding="utf-8")

    # Assert
    assert "default-src 'self'" in tauri_conf["app"]["security"]["csp"]
    assert "store:default" not in default_caps["permissions"]
    assert "longPathAware" in manifest_xml


def _load_generate_sbom_module() -> Any:
    script_path = ROOT / "tools" / "generate_sbom.py"
    spec = importlib.util.spec_from_file_location("fuse_generate_sbom", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cyclonedx_v16_sbom_schema_keys_and_strict_validation() -> None:
    # Arrange
    sbom_mod = _load_generate_sbom_module()
    validator = JsonStrictValidator(SchemaVersion.V1_6)

    # Act
    sbom: dict[str, Any] = sbom_mod.build_sbom(ROOT, unpinned_python=True)
    validation_error = validator.validate_str(json.dumps(sbom))

    # Assert
    assert validation_error is None
    assert sbom["bomFormat"] == "CycloneDX"
    assert sbom["specVersion"] == "1.6"
    assert re.fullmatch(
        r"urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-5[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}",
        str(sbom.get("serialNumber", "")),
    )
    assert sbom["version"] == 1
    metadata = sbom["metadata"]
    assert isinstance(metadata["timestamp"], str)
    assert metadata["component"]["name"] == "FUSE"
    assert metadata["component"]["type"] == "application"
    expected_app_ver = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))["version"]
    assert metadata["component"]["version"] == expected_app_ver
    assert metadata["component"]["version"].replace("-rc", "rc") == __version__
    components = sbom["components"]
    assert len(components) >= 40
    purls = [str(comp.get("purl", "")) for comp in components]
    assert any(p.startswith("pkg:pypi/") for p in purls)
    assert any(p.startswith("pkg:cargo/") for p in purls)
    assert any(p.startswith("pkg:npm/") for p in purls)


@pytest.mark.asyncio
async def test_slt_html_csp_nonce_offline_assets_and_single_use_ticket_contract(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    # Arrange
    review_dir = temp_project_store.project_dir / "review"
    review_dir.mkdir(exist_ok=True)
    cand_pq = (review_dir / "round_rcsp_candidates.parquet").as_posix()
    with contextlib.closing(temp_project_store.get_duckdb_cursor()) as con:
        con.execute("CREATE TABLE src_a (unique_id VARCHAR, fn VARCHAR, source_dataset VARCHAR)")
        con.execute("INSERT INTO src_a VALUES ('1', 'John', 'src_a')")
        con.execute("CREATE TABLE src_b (unique_id VARCHAR, fn VARCHAR, source_dataset VARCHAR)")
        con.execute("INSERT INTO src_b VALUES ('1', 'John', 'src_b')")
        con.execute(
            f"COPY (SELECT 'src_a:1' AS anchor_uid, '1' AS unique_id_l, '1' AS unique_id_r, 'src_a' AS source_dataset_l, 'src_b' AS source_dataset_r, 4.5 AS match_weight, 0.9 AS match_probability) TO '{cand_pq}' (FORMAT PARQUET)"
        )
    cfg = temp_project_store.read_config()
    temp_project_store.write_config(
        {**cfg, "link_type": "link_only", "input_tables": {"src_a": "src_a", "src_b": "src_b"}}
    )

    # Act
    ticket_resp = await client.get(
        "/api/v1/review/tool-ticket", params={"record_id": "src_a:1:src_b:1", "round_id": "rcsp"}
    )
    ticket_id = ticket_resp.json()["ticket_id"]
    page_resp = await client.get(f"/api/v1/review/tool/{ticket_id}")
    replay_resp = await client.get(f"/api/v1/review/tool/{ticket_id}")

    # Assert
    assert page_resp.status_code == 200
    assert "text/html" in page_resp.headers.get("content-type", "")
    assert "x-frame-options" not in {k.lower() for k in page_resp.headers}
    csp_header = page_resp.headers.get("content-security-policy", "")
    nonce_match = re.search(r"script-src 'nonce-([0-9a-f]{32})'", csp_header)
    assert nonce_match is not None
    nonce = nonce_match.group(1)
    assert "default-src 'none'" in csp_header
    assert "frame-ancestors" in csp_header
    html_text = page_resp.text
    script_tags = re.findall(r"<script\b[^>]*>", html_text, flags=re.IGNORECASE)
    assert len(script_tags) >= 2
    assert all(f'nonce="{nonce}"' in tag for tag in script_tags)
    assert f'data-fuse-nonce="{nonce}"' in html_text
    assert "fonts.googleapis.com" not in html_text
    assert "fonts.gstatic.com" not in html_text
    assert "John" in html_text
    assert replay_resp.status_code == 401
    assert "application/problem+json" in replay_resp.headers.get("content-type", "")
