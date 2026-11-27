"""Unit tests for observability: zero-PII diagnostics snapshot/bundle scrubbing and LRU/TTL cache invalidation."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import logging
import subprocess
import sys
import threading
import time
import zipfile
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import duckdb
import pytest
from fastapi.testclient import TestClient
from starlette.responses import Response

from fused_engine.api import deps
from fused_engine.app import create_app
from fused_engine.cache import cache, fused_key_builder, invalidate_cache_sync
from fused_engine.diagnostics import _TAIL, _jl, build_diagnostics_bundle, scrub_sensitive_text
from fused_engine.jobs.context import CancellableCursor, get_recent_sql_traces
from fused_engine.jobs.events import event_bus
from fused_engine.jobs.manager import job_manager
from fused_engine.logging import bind_context_vars, clear_context_vars, job_file_log_context, redact_sql_literals, scrub_pii_paths_and_tokens
from fused_engine.storage.models import Job, JobCheckpoint
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path
from types import SimpleNamespace

CANARIES = ("999-88-7777", "alice.canary@example.org", "AliceSecretCustomer", "tok_secret_9f8e", "CanaryAnalyst")


class _DummyCtx:
    def __init__(self, job_id: str, store: ProjectStore) -> None:
        self.job_id = job_id
        self.store = store
        self.params: dict[str, Any] = {}

    def check_cancelled(self) -> None:
        return None

    def is_cancelled(self) -> bool:
        return False


def test_zero_pii_redaction_and_json_line_whitelist(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify redact_sql_literals, scrub_pii_paths_and_tokens, and _jl field allow-listing."""
    ssn, email, name, token, user = CANARIES
    monkeypatch.setenv("FUSED_TOKEN", token)
    monkeypatch.setenv("USERNAME", user)
    monkeypatch.setenv("USERPROFILE", rf"C:\Users\{user}")

    for q in (f"SELECT x FROM customers WHERE ssn='{ssn}' AND pay>185000", f"SELECT '{name}', '{email}'"):
        masked = redact_sql_literals(q)
        assert all(leak not in masked for leak in (ssn, email, name, "185000"))

    scrubbed = scrub_pii_paths_and_tokens(rf"Bearer {token} C:\Users\{user}\p.csv {email} {ssn}")
    assert "[REDACTED_TOKEN]" in scrubbed
    assert all(c not in scrubbed for c in (token, user, email, ssn))
    assert "secret@example.com" not in scrub_pii_paths_and_tokens("SELECT $q$secret@example.com$q$")
    assert "secret@example.com" not in redact_sql_literals("SELECT $q$secret@example.com$q$")

    jl_std = _jl(json.dumps({"message": "ok", "event": {"nested": {"mail": "secret@example.com", "tok": token}}}), token)
    jl_custom = _jl(json.dumps({"nested": {"mail": "secret@example.com", "path": rf"C:\Users\{user}\a.csv"}}), token)
    assert all(leak not in jl_std and leak not in jl_custom for leak in ("secret@example.com", token, user))

    jl_custom_fields = _jl(
        json.dumps({"timestamp": "2026-01-01T00:00:00Z", "level": "INFO", "message": "job done", "duration_ms": 120, "pair_count": 50, "custom_note": f"Analyst note with token {token} and C:\\Users\\{user}\\a.txt"}), token
    )
    d_custom = json.loads(jl_custom_fields)
    assert list(d_custom.keys()) == ["timestamp", "level", "message"]


def _seed_canary_store(store: ProjectStore, ssn: str, email: str, name: str, user: str) -> None:
    store.initialize_layout(project_name=f"Proj {name} {ssn}")
    cfg: dict[str, Any] = store.read_config()
    cfg.update(
        {
            "link_mode": "link_only",
            "sources": [{"name": name, "path": rf"C:\Users\{user}\Desktop\secret_customers.csv"}],
            "macros": [{"id": "m1", "name": name, "input_column": name, "output_column": "c", "steps": [{"type": "trim", "params": {"s": email}}]}],
        }
    )
    store.write_config(cfg)
    with store.uow() as s:
        jb = Job(id="job-c1", kind="profile", params_json={"v": name, "e": email}, status="failed", progress=0.5, error=rf"Fail '{name}' C:\Users\{user}\x.csv")
        cp = JobCheckpoint(job_id="job-c1", step="block_slice", chunk_key="slice_1_of_1", status="done", output_path=rf"C:\Users\{user}\p\blocked_slice_1_part_0.parquet", row_count=42, duration_ms=12)
        s.add_all([jb, cp])


def test_zero_pii_diagnostics_snapshot_and_bundle_scrubbing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify diagnostics snapshot, SQL trace ring buffer, and zip bundle scrub all PII literals, paths, and tokens."""
    ssn, email, name, token, user = CANARIES
    monkeypatch.setenv("FUSED_TOKEN", token)
    monkeypatch.setenv("USERNAME", user)
    monkeypatch.setenv("USERPROFILE", rf"C:\Users\{user}")

    with ProjectStore(tmp_path / "diag_proj") as store:
        _seed_canary_store(store, ssn, email, name, user)
        bind_context_vars(job_id="job-c1")
        with job_file_log_context(store.logs_dir, "job-c1") as lf:
            logging.getLogger("fused_engine.canary").error("Reject '%s' %s %s C:\\Users\\%s\\r.csv", name, email, token, user)
            assert lf is not None
            assert lf.exists()
        clear_context_vars()

        con = duckdb.connect(":memory:")
        cur = CancellableCursor(con.cursor(), _DummyCtx("job-c1", store))
        cur.execute(f"SELECT '{name}', '{ssn}'")
        with pytest.raises(duckdb.Error):
            cur.execute(f"SELECT x FROM missing_tbl WHERE e = '{email}'")
        cur.close()
        con.close()
        traces = get_recent_sql_traces()
        assert len(traces) >= 2
        assert all(name not in json.dumps(t) and ssn not in json.dumps(t) for t in traces[-2:])

        app = create_app(defer_warmup=False)
        app.dependency_overrides[deps.get_optional_store] = lambda: store
        app.dependency_overrides[deps.get_current_store] = lambda: store
        hdrs = {"Authorization": f"Bearer {token}", "x-request-id": "req-corr-123"}
        with TestClient(app) as test_client:
            snap = test_client.get("/api/v1/system/diagnostics-snapshot", headers=hdrs).json()
            err = test_client.get("/api/v1/jobs/non-existent", headers=hdrs)

        raw_json = json.dumps(snap)
        assert all(c not in raw_json for c in (*CANARIES, "secret_customers.csv"))
        assert snap["project"]["link_type"] == "link_only"
        assert snap["project"]["source_count"] == 1
        assert snap["recent_jobs"][0]["checkpoints"][0]["artifact_name"] == "blocked_slice_1_part_0.parquet"
        assert "job-c1.log" in snap["recent_job_logs"]
        assert err.json()["request_id"] == "req-corr-123"
        assert build_diagnostics_bundle(tmp_path / "diag.zip", store.logs_dir, None, token).is_file()
        assert token not in scrub_sensitive_text(f"tok={token}", token)


def test_diagnostics_cli_bundle_manifest_fields(tmp_path: Path) -> None:
    """Verify CLI diagnostics bundle subcommand produces a valid zip manifest."""
    logs_dir = tmp_path / "cli_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    cli_out = tmp_path / "cli_bundle.zip"
    res = subprocess.run([sys.executable, "-m", "fused_engine.diagnostics", "bundle", str(cli_out), str(logs_dir)], capture_output=True, text=True, check=True)
    assert res.returncode == 0
    assert cli_out.is_file()
    with zipfile.ZipFile(cli_out) as zf:
        mf = json.loads(zf.read("manifest.json"))
        assert mf["app_version"] == "0.1.0"
        assert mf["os"] == "windows"
        assert mf["arch"] == "x86_64"


def test_ttl_cache_key_builder_scoping(tmp_path: Path) -> None:
    """Verify fused_key_builder scopes keys by disk project path and distinct in-memory store instance."""

    def _sample(a: int = 1) -> int:
        return a

    s1 = MagicMock(project_dir=tmp_path / "p1")
    s2 = MagicMock(project_dir=tmp_path / "p2")
    k1 = fused_key_builder(_sample, namespace="ns", args=(1,), kwargs={"store": s1, "p": tmp_path / "a.csv", "__fused_cache_request": MagicMock()})
    k1_dup = fused_key_builder(_sample, namespace="ns", args=(1,), kwargs={"store": MagicMock(project_dir=tmp_path / "p1"), "p": tmp_path / "a.csv"})
    k2 = fused_key_builder(_sample, namespace="ns", args=(1,), kwargs={"store": s2, "p": tmp_path / "a.csv"})
    assert k1.startswith("ns:")
    assert k1 == k1_dup
    assert k1 != k2

    with ProjectStore(":memory:", in_memory=True) as mem_a, ProjectStore(":memory:", in_memory=True) as mem_b:
        km_a1 = fused_key_builder(_sample, namespace="ns", args=(), kwargs={"store": mem_a})
        km_a2 = fused_key_builder(_sample, namespace="ns", args=(), kwargs={"store": mem_a})
        km_b = fused_key_builder(_sample, namespace="ns", args=(), kwargs={"store": mem_b})
        assert km_a1 == km_a2
        assert km_a1 != km_b

        @cache(expire=60, namespace="mem_iso")
        def _tagged(store: ProjectStore) -> int:
            return id(store)

        assert _tagged(mem_a) == id(mem_a)
        assert _tagged(mem_b) == id(mem_b)


def test_ttl_cache_deepcopy_expiry_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify @cache TTL expiry, deepcopy mutation isolation, kwargs signature binding, and async caching."""
    calls = 0
    now = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: now)

    @cache(expire=5, namespace="obs_ns")
    def _compute(x: int) -> dict[str, list[int]]:
        nonlocal calls
        calls += 1
        return {"items": [x]}

    r1 = Response()
    r2 = Response()
    r3 = Response()
    out1 = _compute(7, __fused_cache_response=r1)  # type: ignore[call-arg]
    out1["items"].append(99)
    out2 = _compute(7, __fused_cache_response=r2)  # type: ignore[call-arg]
    assert calls == 1
    assert out2 == {"items": [7]}
    assert r1.headers["x-fastapi-cache"] == "MISS"
    assert r2.headers["x-fastapi-cache"] == "HIT"

    now = 106.0
    _ = _compute(7, __fused_cache_response=r3)  # type: ignore[call-arg]
    assert calls == 2
    assert r3.headers["x-fastapi-cache"] == "MISS"
    assert invalidate_cache_sync("obs_ns") == 1
    _ = _compute(7)
    assert calls == 3
    assert invalidate_cache_sync("obs_ns") == 1

    @cache(expire=60, namespace="var_kw_ns")
    def _func_with_kwargs(x: int, **kwargs: Any) -> dict[str, Any]:
        return {"x": x, "extra": kwargs}

    param_names = list(inspect.signature(_func_with_kwargs).parameters.keys())
    assert "__fused_cache_response" in param_names
    assert param_names.index("__fused_cache_response") < param_names.index("kwargs")
    assert _func_with_kwargs(10, tag="test") == {"x": 10, "extra": {"tag": "test"}}

    @cache(expire=60, namespace="async_ns")
    async def _async_compute(v: int) -> dict[str, int]:
        return {"val": v * 2}

    assert inspect.iscoroutinefunction(_async_compute)
    r_async1 = Response()
    r_async2 = Response()
    res1 = asyncio.run(_async_compute(10, __fused_cache_response=r_async1))  # type: ignore[call-arg]
    res1["val"] = 999
    res2 = asyncio.run(_async_compute(10, __fused_cache_response=r_async2))  # type: ignore[call-arg]
    assert res1 == {"val": 999}
    assert res2 == {"val": 20}
    assert r_async1.headers["x-fastapi-cache"] == "MISS"
    assert r_async2.headers["x-fastapi-cache"] == "HIT"


def test_cache_generation_concurrency_and_namespace_isolation() -> None:
    """Verify _GEN guard prevents stale pre-invalidation overwrites, thread safety, and per-namespace isolation."""
    entered = threading.Event()
    proceed = threading.Event()
    ver = 1

    @cache(expire=60, namespace="gen_ns")
    def _guarded(k: int) -> int:
        if ver == 1 and not entered.is_set():
            entered.set()
            assert proceed.wait(timeout=5.0)
            return 1
        return ver + k - k

    t_miss = threading.Thread(target=lambda: _guarded(1))
    t_miss.start()
    assert entered.wait(timeout=5.0)
    ver = 2
    invalidate_cache_sync("gen_ns")
    proceed.set()
    t_miss.join(timeout=5.0)
    assert _guarded(1) == 2

    @cache(expire=60, namespace="conc_ns")
    def _conc(i: int) -> list[int]:
        return [i, i + 1]

    def _worker(idx: int) -> int:
        if idx % 5 == 0:
            invalidate_cache_sync("conc_ns")
        return _conc(idx % 8)[0]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        assert len(list(ex.map(_worker, range(64)))) == 64

    entered_a = threading.Event()
    proceed_a = threading.Event()
    calls_a = 0

    @cache(expire=60, namespace="ns_a")
    def _long_running_a(x: int) -> int:
        nonlocal calls_a
        calls_a += 1
        if not entered_a.is_set():
            entered_a.set()
            assert proceed_a.wait(timeout=5.0)
        return x * 10

    t_a = threading.Thread(target=lambda: _long_running_a(3))
    t_a.start()
    assert entered_a.wait(timeout=5.0)
    invalidate_cache_sync("ns_b")
    proceed_a.set()
    t_a.join(timeout=5.0)
    assert calls_a == 1
    assert _long_running_a(3) == 30
    assert calls_a == 1


def test_build_diagnostics_bundle_tail_slice_and_quoted_pii_scrubbing(tmp_path: Path) -> None:
    """Verify build_diagnostics_bundle seeks >_TAIL fused_engine.log without partial-line leaks and scrubs E'...'/$$...$$ literals."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    sliced_line = json.dumps({"timestamp": "2026-11-18T00:00:00Z", "level": "info", "pad": "x" * (_TAIL + 512), "unapproved_ctx": "PartialTailLeakSecret"})
    tail_line = json.dumps(
        {
            "timestamp": "2026-11-18T00:00:01Z",
            "level": "error",
            "message": "SQL E'Alice\\'s Secret' N'BobSecret' 'MultiLine\nCarolSecret' $$DollarSecret$$ $tag$TagSecret$tag$ dir='C:\\SecretDir\\' Couldn't open file, don't retry",
            "extra_secret": "UnapprovedJsonSecret",
        }
    )
    (logs_dir / "fused_engine.log").write_text(f"{sliced_line}\n{tail_line}\n", encoding="utf-8")

    out_zip = build_diagnostics_bundle(tmp_path / "tail_diag.zip", logs_dir, None, "tok_secret_tail")

    with zipfile.ZipFile(out_zip) as zf:
        bundled = zf.read("fused_engine.log").decode("utf-8")
    for leak in ("PartialTailLeakSecret", "UnapprovedJsonSecret", "Alice", "BobSecret", "CarolSecret", "DollarSecret", "TagSecret", "SecretDir"):
        assert leak not in bundled
    parsed = json.loads(bundled.strip())
    assert list(parsed.keys()) == ["timestamp", "level", "message"]
    assert "Couldn't open file, don't retry" in parsed["message"]
    assert scrub_sensitive_text(r"open 'C:\SecretDir\' next='BobSecret' nat=N'D:\NatDir\' esc=E'Alice\'s\\' Couldn't") == "open '?' next='?' nat='?' esc='?' Couldn't"
    assert scrub_sensitive_text(r"err='Alice\'s Secret' nat=N'Alice\'s Secret' dir='C:\SecretDir\' Couldn't") == "err='?' nat='?' dir='?' Couldn't"


def test_build_diagnostics_bundle_raw_logs_and_file_lock_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify raw logs drop mid-line >_TAIL seek cuts and PermissionError on open is handled cleanly."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    broken_head = b"panic C:\\Us"
    broken_tail = b"ers\\AliceCanary\\secret.txt\n"
    clean_tail = b"clean tail\n"
    pad = b"z" * (_TAIL - len(broken_tail) - len(clean_tail) - 1) + b"\n"
    raw_log = broken_head + broken_tail + pad + clean_tail
    for name in ("rust_panic.log", "native_crash.log", "sidecar_boot.log.1"):
        (logs_dir / name).write_bytes(raw_log)

    out_zip = build_diagnostics_bundle(tmp_path / "raw_tail_diag.zip", logs_dir)
    with zipfile.ZipFile(out_zip) as zf:
        for name in ("rust_panic.log", "native_crash.log", "sidecar_boot.log.1"):
            bundled = zf.read(name).decode("utf-8")
            assert "AliceCanary" not in bundled
            assert "clean tail" in bundled

    (logs_dir / "fused_engine.log").write_text("some log line\n", encoding="utf-8")
    real_open = type(logs_dir).open

    def _mock_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.name == "fused_engine.log":
            raise PermissionError("Being used by another process")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(type(logs_dir), "open", _mock_open)
    lock_zip = tmp_path / "lock_diag.zip"
    build_diagnostics_bundle(lock_zip, logs_dir)
    with zipfile.ZipFile(lock_zip) as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        assert "rust_panic.log" in names
        assert "fused_engine.log" not in names


def _make_fake_http_conn(body: bytes | Exception, expected_tok: str) -> Any:
    class _FakeResp:
        status = 200
        reason = "OK"

        def read(self) -> bytes:
            assert isinstance(body, bytes)
            return body

    class _FakeHTTPConnection:
        def __init__(self, host: str, port: int, timeout: float | None = None) -> None:
            assert (host, port, timeout) == ("127.0.0.1", 8123, 3)

        def request(self, method: str, path: str, headers: dict[str, str] | None = None) -> None:
            assert method == "GET"
            assert path == "/api/v1/system/diagnostics-snapshot"
            assert headers == {"Authorization": f"Bearer {expected_tok}"}

        def getresponse(self) -> _FakeResp:
            if isinstance(body, Exception):
                raise body
            return _FakeResp()

        def close(self) -> None:
            return None

    return _FakeHTTPConnection


def test_json_scrub_forward_slash_paths_and_snapshot_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _jl and build_diagnostics_bundle preserve valid JSON and _KS allow-list when scrubbing forward-slash Windows paths."""
    tok = "tok_secret_fwd"
    payload = {"timestamp": "2026-11-14T00:00:00Z", "message": "loaded", "event": {"path": "C:/Users/OtherAnalyst/input.csv", "items": ["C:/Users/OtherAnalyst/a.csv", tok]}, "secret_extra": "should_be_stripped"}
    parsed = json.loads(_jl(json.dumps(payload), tok))
    assert list(parsed.keys()) == ["timestamp", "message", "event"]
    assert "OtherAnalyst" not in json.dumps(parsed)
    assert parsed["event"]["items"][1] == "[REDACTED_TOKEN]"

    snap_payload = {"project": {"path": "C:/Users/OtherAnalyst/proj"}, "nested": ["C:/Users/OtherAnalyst/f.csv", tok], "count": 42, "active": True, "missing": None}
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    out_zip = tmp_path / "snap_diag.zip"
    monkeypatch.setattr("http.client.HTTPConnection", _make_fake_http_conn(json.dumps(snap_payload).encode("utf-8"), tok))
    build_diagnostics_bundle(out_zip, logs_dir, 8123, tok)
    with zipfile.ZipFile(out_zip) as zf:
        snap = json.loads(zf.read("engine_diagnostics_snapshot.json"))
        assert "OtherAnalyst" not in json.dumps(snap)
        assert snap["nested"][1] == "[REDACTED_TOKEN]"
        assert snap["count"] == 42
        assert snap["active"] is True
        assert snap["missing"] is None

    out_zip_txt = tmp_path / "snap_txt.zip"
    monkeypatch.setattr("http.client.HTTPConnection", _make_fake_http_conn(b"plain C:/Users/OtherAnalyst/x.log " + tok.encode(), tok))
    build_diagnostics_bundle(out_zip_txt, logs_dir, 8123, tok)
    with zipfile.ZipFile(out_zip_txt) as zf:
        raw_snap = zf.read("engine_diagnostics_snapshot.json").decode("utf-8")
        assert "OtherAnalyst" not in raw_snap
        assert tok not in raw_snap

    out_zip_err = tmp_path / "snap_err.zip"
    monkeypatch.setattr("http.client.HTTPConnection", _make_fake_http_conn(OSError(f"connect failed {tok} C:/Users/OtherAnalyst/secret.log"), tok))
    build_diagnostics_bundle(out_zip_err, logs_dir, 8123, tok)
    with zipfile.ZipFile(out_zip_err) as zf:
        mf = json.loads(zf.read("manifest.json"))
        assert mf["engine_reachable"] is False
        assert tok not in mf["engine_error"]
        assert "OtherAnalyst" not in mf["engine_error"]
        assert "[REDACTED_TOKEN]" in mf["engine_error"]
        assert "<REDACTED_USER>" in mf["engine_error"]
        assert "engine_diagnostics_snapshot.json" not in zf.namelist()


def test_system_sse_replay_and_checkpoints(temp_project_store: ProjectStore) -> None:
    """Verify Last-Event-ID SSE replay with limit and checkpoint listing."""
    st = temp_project_store
    with st.get_sqlite_session() as s:
        s.add(Job(id="j_done", kind="profile", status="done", progress=1.0))
        s.flush()
        s.add_all(
            [
                JobCheckpoint(job_id="j_done", step="step_a", chunk_key="c1", status="done", output_path="a.parquet", row_count=10, duration_ms=5),
                JobCheckpoint(job_id="j_done", step="step_b", chunk_key="c2", status="done", output_path="b.parquet", row_count=20, duration_ms=7),
            ]
        )
        s.commit()

    app = create_app(defer_warmup=False)
    app.dependency_overrides[deps.get_optional_store] = lambda: st
    app.dependency_overrides[deps.get_current_store] = lambda: st

    try:
        with TestClient(app) as test_client:
            ev1 = event_bus.publish_job_event("job.progress", job_id="j_sse", kind="profile", progress=0.25, message="p1")
            ev2 = event_bus.publish_job_event("job.progress", job_id="j_sse", kind="profile", progress=0.50, message="p2")
            ev3 = event_bus.publish_job_event("job.done", job_id="j_sse", kind="profile", progress=1.0, message="p3")

            r_hdr = test_client.get("/api/v1/jobs/events?job_id=j_sse&limit=2", headers={"Last-Event-ID": str(ev1.seq)})
            assert r_hdr.status_code == 200
            assert f"id: {ev2.seq}" in r_hdr.text
            assert f"id: {ev3.seq}" in r_hdr.text
            assert f"id: {ev1.seq}" not in r_hdr.text

            r_qry = test_client.get(f"/api/v1/jobs/events?job_id=j_sse&last_event_id={ev2.seq}&limit=1", headers={"Last-Event-ID": "not-an-int"})
            assert r_qry.status_code == 200
            assert f"id: {ev3.seq}" in r_qry.text
            assert f"id: {ev2.seq}" not in r_qry.text

            r_cps = test_client.get("/api/v1/jobs/j_done/checkpoints")
            assert r_cps.status_code == 404
            snap = test_client.get("/api/v1/system/diagnostics-snapshot").json()
            done_job = next(j for j in snap["recent_jobs"] if j["id"] == "j_done")
            assert [c["step"] for c in done_job["checkpoints"]] == ["step_a", "step_b"]
            assert [c["row_count"] for c in done_job["checkpoints"]] == [10, 20]
    finally:
        event_bus.reset()


def test_system_terminal_vs_active_job_cancel_and_shutdown(temp_project_store: ProjectStore) -> None:
    """Verify terminal vs active job cancel endpoints and graceful shutdown signal."""
    st = temp_project_store
    with st.get_sqlite_session() as s:
        s.add(Job(id="j_done", kind="profile", status="done", progress=1.0))
        s.commit()

    app = create_app(defer_warmup=False)
    app.dependency_overrides[deps.get_optional_store] = lambda: st
    app.dependency_overrides[deps.get_current_store] = lambda: st
    app.state.server = SimpleNamespace(should_exit=False)

    try:
        with TestClient(app) as test_client:
            r_term = test_client.post("/api/v1/jobs/j_done/cancel")
            assert r_term.status_code == 200
            assert r_term.json()["cancelled"] is False
            assert r_term.json()["status"] == "done"

            started = threading.Event()

            def _wait_cancel(ctx: Any) -> None:
                started.set()
                ctx.cancel_flag.wait(timeout=5.0)
                ctx.check_cancelled()

            active_id = job_manager.submit_job(st, kind="profile", params={}, runner=_wait_cancel)
            assert started.wait(timeout=5.0)
            r_act = test_client.post(f"/api/v1/jobs/{active_id}/cancel")
            assert r_act.status_code == 200
            assert r_act.json()["cancelled"] is True
            assert r_act.json()["status"] == "cancelled"
            assert job_manager.wait_for_store_idle(st, timeout=5.0)

            r_shut = test_client.post("/api/v1/system/shutdown")
            assert r_shut.status_code == 200
            assert r_shut.json() == {"status": "shutting_down"}
            assert app.state.shutdown_event.is_set() is True
            assert app.state.server.should_exit is True
    finally:
        event_bus.reset()


def test_scrub_sensitive_text_boundaries_and_null_config_lists(temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify scrub_sensitive_text boundary redaction and diagnostics-snapshot null config handling."""
    monkeypatch.setenv("USERPROFILE", r"C:\Users\al")
    monkeypatch.setenv("USERNAME", "al")
    monkeypatch.setenv("USER", "al")

    for raw, expected in (
        (r"C:\Users\alice\secret.csv", r"C:\Users\<REDACTED_USER>\secret.csv"),
        (r"C:\Users\al_admin\secret.csv", r"C:\Users\<REDACTED_USER>\secret.csv"),
        (r"C:\Users\<REDACTED_USER>ice\secret.csv", r"C:\Users\<REDACTED_USER>\secret.csv"),
        (r"C:\Users\al: denied", r"C:\Users\<REDACTED_USER>: denied"),
        (r"C:\Users\John Doe", r"C:\Users\<REDACTED_USER>"),
        (r"C:\Users\John Doe: denied", r"C:\Users\<REDACTED_USER>: denied"),
        (r"C:\Users\John Doe, denied", r"C:\Users\<REDACTED_USER>, denied"),
        (r'{"p":"C:\\Users\\John Doe"}', r'{"p":"C:\\Users\\<REDACTED_USER>"}'),
        ("/Users/alice/secret.csv", "/Users/alice/secret.csv"),
        ("/Users/al: denied", "/Users/<REDACTED_USER>: denied"),
    ):
        assert scrub_sensitive_text(raw) == expected

    cfg = temp_project_store.read_config()
    temp_project_store.write_config({**cfg, "sources": None, "blocking": None, "comparisons": None})
    app = create_app(defer_warmup=False)
    app.dependency_overrides[deps.get_optional_store] = lambda: temp_project_store
    with TestClient(app) as test_client:
        resp = test_client.get("/api/v1/system/diagnostics-snapshot")
    assert resp.status_code == 200
    proj = resp.json()["project"]
    assert proj["source_count"] == 0
    assert proj["blocking_rule_count"] == 0
    assert proj["comparison_count"] == 0
