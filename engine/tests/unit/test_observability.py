"""Unit tests for observability: zero-PII diagnostics snapshot scrubbing and LRU/TTL cache invalidation."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import logging
import os
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import duckdb
import pytest
from fastapi.testclient import TestClient
from starlette.responses import Response

import fused_engine.cache as cache_mod
from fused_engine.api import deps
from fused_engine.app import create_app
from fused_engine.cache import cache, fused_key_builder, get_cache_generation, get_cache_size, invalidate_cache_sync
from fused_engine.jobs.context import CancellableCursor, get_recent_sql_traces
from fused_engine.jobs.events import event_bus
from fused_engine.jobs.manager import job_manager
from fused_engine.logging import (
    _jl,
    bind_context_vars,
    clear_context_vars,
    job_file_log_context,
    redact_sql_literals,
    scrub_pii_paths_and_tokens,
    scrub_value,
)
from fused_engine.storage.models import Job, JobCheckpoint
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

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
    """Verify redact_sql_literals, scrub_pii_paths_and_tokens, scrub_value, and _jl field allow-listing."""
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

    nested_scrubbed = scrub_value({"tup": (email, 7, True, None), "lst": [ssn], "obj": SimpleNamespace(secret=token)})
    assert isinstance(nested_scrubbed["tup"], tuple)
    assert nested_scrubbed["tup"][1:] == (7, True, None)
    assert all(leak not in json.dumps(nested_scrubbed, default=str) for leak in (email, ssn, token))

    jl_std = _jl(
        json.dumps({"message": "ok", "event": {"nested": {"mail": "secret@example.com", "tok": token}}}), token
    )
    jl_custom = _jl(json.dumps({"nested": {"mail": "secret@example.com", "path": rf"C:\Users\{user}\a.csv"}}), token)
    assert all(leak not in jl_std and leak not in jl_custom for leak in ("secret@example.com", token, user))

    jl_custom_fields = _jl(
        json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "level": "INFO",
                "message": "job done",
                "duration_ms": 120,
                "pair_count": 50,
                "custom_note": f"Analyst note with token {token} and C:\\Users\\{user}\\a.txt",
            }
        ),
        token,
    )
    d_custom = json.loads(jl_custom_fields)
    assert list(d_custom.keys()) == ["timestamp", "level", "message"]

    fwd_payload = {
        "timestamp": "2026-11-14T00:00:00Z",
        "message": "loaded",
        "event": {"path": "C:/Users/OtherAnalyst/input.csv", "items": ["C:/Users/OtherAnalyst/a.csv", token]},
        "secret_extra": "should_be_stripped",
    }
    fwd_parsed = json.loads(_jl(json.dumps(fwd_payload), token))
    assert list(fwd_parsed.keys()) == ["timestamp", "message", "event"]
    assert "OtherAnalyst" not in json.dumps(fwd_parsed)
    assert fwd_parsed["event"]["items"][1] == "[REDACTED_TOKEN]"


def _seed_canary_store(store: ProjectStore, ssn: str, email: str, name: str, user: str) -> None:
    store.initialize_layout(project_name=f"Proj {name} {ssn}")
    cfg: dict[str, Any] = store.read_config()
    cfg.update(
        {
            "link_mode": "link_only",
            "sources": [{"name": name, "path": rf"C:\Users\{user}\Desktop\secret_customers.csv"}],
            "macros": [
                {
                    "id": "m1",
                    "name": name,
                    "input_column": name,
                    "output_column": "c",
                    "steps": [{"type": "trim", "params": {"s": email}}],
                }
            ],
        }
    )
    store.write_config(cfg)
    with store.uow() as s:
        jb = Job(
            id="job-c1",
            kind="profile",
            params_json={"v": name, "e": email},
            status="failed",
            progress=0.5,
            error=rf"Fail '{name}' C:\Users\{user}\x.csv",
        )
        cp = JobCheckpoint(
            job_id="job-c1",
            step="block_slice",
            chunk_key="slice_1_of_1",
            status="done",
            output_path=rf"C:\Users\{user}\p\blocked_slice_1_part_0.parquet",
            row_count=42,
            duration_ms=12,
        )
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
            logging.getLogger("fused_engine.canary").error(
                "Reject '%s' %s %s C:\\Users\\%s\\r.csv", name, email, token, user
            )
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
        with TestClient(app, base_url="http://127.0.0.1") as test_client:
            snap = test_client.get("/api/v1/system/diagnostics-snapshot", headers=hdrs).json()
            err = test_client.get("/api/v1/jobs/non-existent", headers=hdrs)

        raw_json = json.dumps(snap)
        assert all(c not in raw_json for c in (*CANARIES, "secret_customers.csv"))
        assert snap["project"]["link_type"] == "link_only"
        assert snap["project"]["source_count"] == 1
        assert snap["recent_jobs"][0]["checkpoints"][0]["artifact_name"] == "blocked_slice_1_part_0.parquet"
        assert "job-c1.log" in snap["recent_job_logs"]
        assert err.json()["request_id"] == "req-corr-123"


def test_ttl_cache_key_builder_scoping(tmp_path: Path) -> None:
    """Verify fused_key_builder scopes keys by disk project path and distinct in-memory store instance."""

    def _sample(a: int = 1) -> int:
        return a

    s1 = MagicMock(project_dir=tmp_path / "p1")
    s2 = MagicMock(project_dir=tmp_path / "p2")
    k1 = fused_key_builder(
        _sample,
        namespace="ns",
        args=(1,),
        kwargs={"store": s1, "p": tmp_path / "a.csv", "__fused_cache_request": MagicMock()},
    )
    k1_dup = fused_key_builder(
        _sample,
        namespace="ns",
        args=(1,),
        kwargs={"store": MagicMock(project_dir=tmp_path / "p1"), "p": tmp_path / "a.csv"},
    )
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


def test_cache_prefixed_namespace_invalidation_and_ordered_lru_eviction() -> None:
    """Verify @cache(namespace='fused-cache:...') invalidation (T1-04) and 256-entry OrderedDict LRU eviction (PA1-A1-05)."""
    invalidate_cache_sync()
    calls = 0

    @cache(expire=60, namespace="fused-cache:prefixed_ns")
    def _prefixed(x: int) -> int:
        nonlocal calls
        calls += 1
        return x * 10

    assert _prefixed(3) == 30
    assert _prefixed(3) == 30
    assert calls == 1
    assert invalidate_cache_sync("prefixed_ns") == 1
    assert _prefixed(3) == 30
    assert calls == 2
    assert invalidate_cache_sync("fused-cache:prefixed_ns") == 1
    assert _prefixed(3) == 30
    assert calls == 3

    invalidate_cache_sync()

    @cache(expire=60, namespace="lru_ns")
    def _lru_item(k: int) -> int:
        return k

    for i in range(256):
        assert _lru_item(i) == i
    assert get_cache_size() == 256

    # Touch key 0 so key 1 becomes the least-recently-used entry
    r_touch = Response()
    _lru_item(0, __fused_cache_response=r_touch)  # type: ignore[call-arg]
    assert r_touch.headers["x-fuse-cache"] == "HIT"

    _lru_item(256)
    assert get_cache_size() == 256

    r_kept = Response()
    r_evicted = Response()
    _lru_item(0, __fused_cache_response=r_kept)  # type: ignore[call-arg]
    _lru_item(1, __fused_cache_response=r_evicted)  # type: ignore[call-arg]
    assert r_kept.headers["x-fuse-cache"] == "HIT"
    assert r_evicted.headers["x-fuse-cache"] == "MISS"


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


def test_cache_key_builder_argument_normalization_and_reserved_kwargs(tmp_path: Path) -> None:
    def _sample(value: int) -> int:
        return value

    kwargs = {"z": 3, "a": 2, "__fused_cache_request": object()}
    key = fused_key_builder(_sample, namespace="scope", args=(1,), kwargs=kwargs)
    assert key == fused_key_builder(
        _sample, namespace="scope", args=(1,), kwargs={"a": 2, "z": 3, "__fused_cache_response": object()}
    )
    assert key != fused_key_builder(_sample, namespace="other", args=(1,), kwargs=kwargs)
    assert key != fused_key_builder(_sample, namespace="scope", args=(2,), kwargs=kwargs)

    project_path = tmp_path / "project"
    assert fused_key_builder(
        _sample, namespace="scope", kwargs={"store": MagicMock(project_dir=project_path)}
    ) == fused_key_builder(_sample, namespace="scope", kwargs={"project_dir": project_path})

    memory_a = MagicMock(in_memory=True)
    memory_b = MagicMock(in_memory=True)
    assert fused_key_builder(_sample, namespace="scope", kwargs={"store": memory_a}) == fused_key_builder(
        _sample, namespace="scope", kwargs={"store": memory_a}
    )
    assert fused_key_builder(_sample, namespace="scope", kwargs={"store": memory_a}) != fused_key_builder(
        _sample, namespace="scope", kwargs={"store": memory_b}
    )


def test_cache_wrapper_signature_expiry_and_root_invalidation(monkeypatch: pytest.MonkeyPatch) -> None:
    invalidate_cache_sync()
    now = 10.0
    calls = 0
    monkeypatch.setattr(time, "monotonic", lambda: now)

    @cache(expire=5, namespace="wrapper_boundary")
    def _compute(value: int, *, multiplier: int = 2) -> int:
        """Return a scaled value."""
        nonlocal calls
        calls += 1
        return value * multiplier

    assert _compute.__name__ == "_compute"
    assert _compute.__doc__ == "Return a scaled value."
    wrapped_compute: Any = _compute
    assert wrapped_compute.__wrapped__.__name__ == "_compute"
    params = inspect.signature(_compute).parameters
    assert params["multiplier"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["__fused_cache_response"].kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError):
        _compute(3, 4)  # type: ignore[call-arg]

    first = Response()
    assert _compute(value=3, multiplier=4, __fused_cache_response=first) == 12  # type: ignore[call-arg]
    assert first.headers["x-fuse-cache"] == "MISS"
    now = 15.0
    expired = Response()
    assert _compute(value=3, multiplier=4, __fused_cache_response=expired) == 12  # type: ignore[call-arg]
    assert expired.headers["x-fuse-cache"] == "MISS"
    assert calls == 2

    @cache(expire=None, namespace="never_expires")
    def _constant() -> bool:
        return False

    assert _constant() is False
    cached_false = Response()
    assert _constant(__fused_cache_response=cached_false) is False  # type: ignore[call-arg]
    assert cached_false.headers["x-fuse-cache"] == "HIT"

    assert invalidate_cache_sync("fused-cache") == 2
    cleared = Response()
    assert _compute(value=3, multiplier=4, __fused_cache_response=cleared) == 12  # type: ignore[call-arg]
    assert cleared.headers["x-fuse-cache"] == "MISS"


def test_cache_mutation_boundary_edge_cases(tmp_path: Path) -> None:
    """Kill remaining cache.py boundary mutants: ns_gen+=1 twice, is-True, dynamic keys, async @wraps, frozen kw-only."""
    invalidate_cache_sync()
    _, ns_before = get_cache_generation()
    invalidate_cache_sync("aaa_ns")
    invalidate_cache_sync("aaa_ns")
    assert get_cache_generation()[1] == ns_before + 2

    def _fn(a_param: int, z_param: int, __fused_cache_response: Any = None) -> int:
        return a_param + z_param

    store_key = "".join(["st", "ore"])
    project_path = tmp_path / "proj_dyn"
    assert fused_key_builder(
        _fn, namespace="ns", kwargs={store_key: SimpleNamespace(project_dir=project_path)}
    ) == fused_key_builder(_fn, namespace="ns", kwargs={"project_dir": project_path})

    plain_obj = SimpleNamespace(project_dir=project_path)
    int_one_obj = SimpleNamespace(in_memory=1, project_dir=project_path)
    assert fused_key_builder(_fn, namespace="ns", kwargs={"store": plain_obj}) == fused_key_builder(
        _fn, namespace="ns", kwargs={"project_dir": project_path}
    )
    assert fused_key_builder(_fn, namespace="ns", kwargs={"store": int_one_obj}) == fused_key_builder(
        _fn, namespace="ns", kwargs={"project_dir": project_path}
    )

    wrapped_sig = inspect.signature(cache(namespace="sig_ns")(_fn))
    assert list(wrapped_sig.parameters) == ["a_param", "z_param", "__fused_cache_response"]

    @cache(namespace="async_ns")
    async def _async_fn(x: int) -> int:
        """Async doc."""
        return x + 1

    assert _async_fn.__name__ == "_async_fn"
    assert _async_fn.__doc__ == "Async doc."

    assert cache_mod._FrozenDict(items={"k": 1}) == {"k": 1}
    assert cache_mod._FrozenList(items=[1, 2]) == [1, 2]

    @cache(namespace="zzz_ns")
    def _zzz() -> int:
        return 7

    assert _zzz() == 7
    assert invalidate_cache_sync("".join(["fused", "-cache"])) >= 1


def test_system_sse_replay_and_checkpoints(temp_project_store: ProjectStore) -> None:
    """Verify Last-Event-ID SSE replay with limit and checkpoint listing."""
    st = temp_project_store
    with st.get_sqlite_session() as s:
        s.add(Job(id="j_done", kind="profile", status="done", progress=1.0))
        s.flush()
        s.add_all(
            [
                JobCheckpoint(
                    job_id="j_done",
                    step="step_a",
                    chunk_key="c1",
                    status="done",
                    output_path="a.parquet",
                    row_count=10,
                    duration_ms=5,
                ),
                JobCheckpoint(
                    job_id="j_done",
                    step="step_b",
                    chunk_key="c2",
                    status="done",
                    output_path="b.parquet",
                    row_count=20,
                    duration_ms=7,
                ),
            ]
        )
        s.commit()

    app = create_app(defer_warmup=False)
    app.dependency_overrides[deps.get_optional_store] = lambda: st
    app.dependency_overrides[deps.get_current_store] = lambda: st
    auth_hdrs = {"Authorization": f"Bearer {os.environ['FUSED_TOKEN']}"}

    try:
        with TestClient(app, base_url="http://127.0.0.1", headers=auth_hdrs) as test_client:
            ev1 = event_bus.publish_job_event(
                "job.progress", job_id="j_sse", kind="profile", progress=0.25, message="p1"
            )
            ev2 = event_bus.publish_job_event(
                "job.progress", job_id="j_sse", kind="profile", progress=0.50, message="p2"
            )
            ev3 = event_bus.publish_job_event("job.done", job_id="j_sse", kind="profile", progress=1.0, message="p3")

            r_hdr = test_client.get("/api/v1/jobs/events?job_id=j_sse&limit=2", headers={"Last-Event-ID": str(ev1.seq)})
            assert r_hdr.status_code == 200
            assert f"id: {ev2.seq}" in r_hdr.text
            assert f"id: {ev3.seq}" in r_hdr.text
            assert f"id: {ev1.seq}" not in r_hdr.text

            r_qry = test_client.get(
                f"/api/v1/jobs/events?job_id=j_sse&last_event_id={ev2.seq}&limit=1",
                headers={"Last-Event-ID": "not-an-int"},
            )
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
    auth_hdrs = {"Authorization": f"Bearer {os.environ['FUSED_TOKEN']}"}

    try:
        with TestClient(app, base_url="http://127.0.0.1", headers=auth_hdrs) as test_client:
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


def test_diagnostics_snapshot_null_config_lists(temp_project_store: ProjectStore) -> None:
    """Verify diagnostics-snapshot handles null config lists cleanly."""
    cfg = temp_project_store.read_config()
    temp_project_store.write_config({**cfg, "sources": None, "blocking": None, "comparisons": None})
    app = create_app(defer_warmup=False)
    app.dependency_overrides[deps.get_optional_store] = lambda: temp_project_store
    auth_hdrs = {"Authorization": f"Bearer {os.environ['FUSED_TOKEN']}"}
    with TestClient(app, base_url="http://127.0.0.1", headers=auth_hdrs) as test_client:
        resp = test_client.get("/api/v1/system/diagnostics-snapshot")
    assert resp.status_code == 200
    proj = resp.json()["project"]
    assert proj["source_count"] == 0
    assert proj["blocking_rule_count"] == 0
    assert proj["comparison_count"] == 0


def test_cache_frozen_payload_avoids_deepcopy_and_serializes_with_orjson(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify PR 0.6-02: @cache avoids copy.deepcopy for JSON/Pydantic payloads, blocks HIT mutation, and works with FastAPI + CustomORJSONResponse."""
    import copy

    import fused_engine.cache as cache_mod
    from fused_engine.schemas import ChartResponse, TableSummary

    invalidate_cache_sync()
    deepcopy_calls = 0
    orig_deepcopy = copy.deepcopy

    def _spy_deepcopy(obj: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal deepcopy_calls
        deepcopy_calls += 1
        return orig_deepcopy(obj, *args, **kwargs)

    monkeypatch.setattr(cache_mod, "deepcopy", _spy_deepcopy)

    @cache(expire=60, namespace="frozen_chart")
    def _chart(tag: str) -> ChartResponse:
        return ChartResponse(kind="completeness", spec={"tag": tag, "rows": [{"x": 1}, {"x": 2}]})

    @cache(expire=60, namespace="frozen_tbls")
    def _tables() -> list[TableSummary]:
        return [TableSummary(name="src_a", type="table", backend="duckdb", approx_row_count=5)]

    @cache(expire=60, namespace="frozen_tup")
    def _tup() -> tuple[ChartResponse, dict[str, list[int]]]:
        return (ChartResponse(kind="k", spec={"v": [1]}), {"nums": [1, 2]})

    # MISS + HIT on BaseModel, list[BaseModel], and tuple perform ZERO deepcopy calls
    m1 = _chart("a")
    m2 = _chart("a")
    t1 = _tables()
    t2 = _tables()
    tp1 = _tup()
    tp2 = _tup()
    assert deepcopy_calls == 0
    assert m1 == m2
    assert t1 == t2
    assert tp1 == tp2

    # Cached HIT payloads reject nested mutations while top-level BaseModel edits remain isolated
    with pytest.raises(TypeError, match="read-only"):
        m2.spec["tag"] = "mutated"
    with pytest.raises(TypeError, match="read-only"):
        m2.spec["rows"].append({"x": 3})  # type: ignore[union-attr]
    m2.kind = "other"
    assert _chart("a").kind == "completeness"
    assert copy.copy(m2.spec) == {"tag": "a", "rows": [{"x": 1}, {"x": 2}]}
    assert copy.deepcopy(m2.spec) == {"tag": "a", "rows": [{"x": 1}, {"x": 2}]}
    assert copy.copy(m2.spec["rows"]) == [{"x": 1}, {"x": 2}]

    @cache(expire=60, namespace="mutable_set")
    def _get_set() -> set[int]:
        return {1, 2}

    s1 = _get_set()
    s1.add(99)
    assert _get_set() == {1, 2}
    assert deepcopy_calls >= 2


def test_cache_frozen_fastapi_orjson_serialization() -> None:
    """Verify cached ChartResponse and list[TableSummary] serialize cleanly through FastAPI + CustomORJSONResponse."""
    from fastapi import FastAPI

    from fused_engine.api.responses import CustomORJSONResponse
    from fused_engine.schemas import ChartResponse, TableSummary

    invalidate_cache_sync()

    @cache(expire=60, namespace="frozen_ep_chart")
    def _chart() -> ChartResponse:
        return ChartResponse(kind="completeness", spec={"rows": [{"x": 1}, {"x": 2}]})

    @cache(expire=60, namespace="frozen_ep_tbls")
    def _tables() -> list[TableSummary]:
        return [TableSummary(name="src_a", type="table", backend="duckdb", approx_row_count=5)]

    mini_app = FastAPI()

    @mini_app.get("/chart", response_model=ChartResponse, response_class=CustomORJSONResponse)
    def _ep_chart() -> ChartResponse:
        return _chart()

    @mini_app.get("/tables", response_model=list[TableSummary], response_class=CustomORJSONResponse)
    def _ep_tables() -> list[TableSummary]:
        return _tables()

    with TestClient(mini_app) as client:
        assert client.get("/chart").status_code == 200
        r_c = client.get("/chart")
        assert client.get("/tables").status_code == 200
        r_t = client.get("/tables")
    assert r_c.status_code == 200
    assert r_c.json()["spec"]["rows"] == [{"x": 1}, {"x": 2}]
    assert r_t.status_code == 200
    assert r_t.json()[0]["name"] == "src_a"


def test_cache_nested_model_isolation_and_stdlib_immutables_thaw() -> None:
    """Verify w5-verifier #1: datetime/UUID/Decimal/Enum never leak _MutableBox, nested BaseModels stay isolated on HIT, and dicts with models/boxes thaw."""
    import datetime
    import decimal
    import enum
    import uuid
    import warnings

    from fastapi import FastAPI
    from pydantic import BaseModel

    from fused_engine.api.responses import CustomORJSONResponse
    from fused_engine.schemas import ColumnSchema, TableSchemaResponse

    class _Mode(enum.Enum):
        FAST = "fast"

    class _RichPayload(BaseModel):
        created_at: datetime.datetime
        uid: uuid.UUID
        amount: decimal.Decimal
        mode: _Mode
        tags: set[str]

    invalidate_cache_sync()
    ts = datetime.datetime(2026, 12, 7, 12, 0, tzinfo=datetime.UTC)
    uid = uuid.uuid4()

    @cache(expire=60, namespace="rich_model")
    def _get_rich() -> _RichPayload:
        return _RichPayload(created_at=ts, uid=uid, amount=decimal.Decimal("1.5"), mode=_Mode.FAST, tags={"a"})

    @cache(expire=60, namespace="nested_schema")
    def _get_schema() -> TableSchemaResponse:
        return TableSchemaResponse(
            table_name="src_a",
            backend="duckdb",
            columns=[ColumnSchema(name="id", type="INT", nullable=False, primary_key=True)],
        )

    @cache(expire=60, namespace="dict_with_box")
    def _get_mixed_dict() -> dict[str, Any]:
        return {"ts": ts, "col": ColumnSchema(name="fn", type="VARCHAR", nullable=True, primary_key=False), "s": {1}}

    _ = _get_rich()
    rich_hit = _get_rich()
    assert isinstance(rich_hit.created_at, datetime.datetime)
    assert rich_hit.uid == uid
    assert rich_hit.amount == decimal.Decimal("1.5")
    assert rich_hit.mode is _Mode.FAST
    assert rich_hit.tags == {"a"}
    rich_hit.tags.add("mutated")
    assert _get_rich().tags == {"a"}

    _ = _get_schema()
    sch_hit = _get_schema()
    sch_hit.columns[0].name = "CORRUPTED"
    assert _get_schema().columns[0].name == "id"

    _ = _get_mixed_dict()
    d_hit = _get_mixed_dict()
    assert isinstance(d_hit["ts"], datetime.datetime)
    d_hit["col"].name = "CORRUPTED"
    d_hit["s"].add(99)
    d_hit2 = _get_mixed_dict()
    assert d_hit2["col"].name == "fn"
    assert d_hit2["s"] == {1}

    # Verify orjson / FastAPI serialization emits zero warnings and valid JSON
    raw_bytes = CustomORJSONResponse(d_hit2).body
    assert b'"fn"' in raw_bytes
    app_rich = FastAPI()

    @app_rich.get("/rich", response_model=_RichPayload, response_class=CustomORJSONResponse)
    def _ep_rich() -> _RichPayload:
        return _get_rich()

    with warnings.catch_warnings(record=True) as caught, TestClient(app_rich) as client:
        warnings.simplefilter("always")
        resp = client.get("/rich")
    assert resp.status_code == 200
    assert resp.json()["uid"] == str(uid)
    assert not any("PydanticSerializationUnexpectedValue" in str(w.message) for w in caught)


def test_cache_pure_frozen_zero_copy_fast_path_and_nested_thaw_isolation() -> None:
    """Verify pure frozen dict/list cache hits return identical read-only objects while nested mutable items thaw fresh copies."""
    import dataclasses

    from pydantic import BaseModel

    from fused_engine import cache as cache_mod

    class _Item(BaseModel):
        label: str

    cache_mod.invalidate_cache_sync("obs_fast")

    @cache_mod.cache(expire=None, namespace="obs_fast")
    def _pure_dict() -> dict[str, Any]:
        return {"rows": [1, 2, {"k": "v"}], "ok": True}

    @cache_mod.cache(expire=None, namespace="obs_fast")
    def _pure_list() -> list[Any]:
        return [{"a": 1}, [2, 3]]

    @cache_mod.cache(expire=None, namespace="obs_fast")
    def _nested_list_model() -> list[dict[str, Any]]:
        return [{"item": _Item(label="orig"), "bag": {1}}]

    _ = _pure_dict()
    d_hit1 = _pure_dict()
    d_hit2 = _pure_dict()
    assert d_hit1 is d_hit2
    assert d_hit1["rows"] is d_hit2["rows"]
    with pytest.raises(TypeError):
        d_hit1["new"] = 1

    _ = _pure_list()
    l_hit1 = _pure_list()
    l_hit2 = _pure_list()
    assert l_hit1 is l_hit2
    with pytest.raises(TypeError):
        l_hit1.append(99)

    _ = _nested_list_model()
    m_hit1 = _nested_list_model()
    m_hit2 = _nested_list_model()
    assert m_hit1 is not m_hit2
    assert m_hit1[0] is not m_hit2[0]
    m_hit1[0]["item"].label = "mutated"
    m_hit1[0]["bag"].add(2)
    assert m_hit2[0]["item"].label == "orig"
    assert m_hit2[0]["bag"] == {1}

    box = cache_mod._MutableBox({1})
    assert not hasattr(box, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        box.value = {2}  # type: ignore[misc]
    assert cache_mod._FrozenDict._needs_thaw is False
    assert cache_mod._FrozenList._needs_thaw is False
    assert cache_mod._FrozenDict({"a": 1})._needs_thaw is False
    assert cache_mod._FrozenList([1])._needs_thaw is False
    assert isinstance(m_hit1, cache_mod._FrozenList)
    assert m_hit1._needs_thaw is True
    assert isinstance(m_hit1[0], cache_mod._FrozenDict)
    assert m_hit1[0]._needs_thaw is True


def test_f007_and_f027_token_redaction_and_linear_sql_scanner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify F-007 (JSON-quoted/escaped/dict-keyed FUSED_TOKEN) and F-027 (parity-inversion, apostrophes, linear $tag$)."""
    monkeypatch.delenv("FUSED_TOKEN", raising=False)

    # F-007: JSON-quoted, JSON-escaped, single-quoted, unterminated, and dict-keyed FUSED_TOKEN (even with env unset)
    for raw, secret in (
        ('{"FUSED_TOKEN": "tok_json_secret_1", "ok": 1}', "tok_json_secret_1"),
        (r"{\"FUSED_TOKEN\": \"tok_esc_\"secret_2\"}", "tok_esc_"),
        ("{'fused_token': 'tok_sq_secret_3'}", "tok_sq_secret_3"),
        ('FUSED_TOKEN="tok_unterm_4\nkeep_next_line', "tok_unterm_4"),
        ("Bearer token.secret_5", "token.secret_5"),
    ):
        scrubbed = scrub_pii_paths_and_tokens(raw)
        assert secret not in scrubbed
        assert "[REDACTED_TOKEN]" in scrubbed
    assert "keep_next_line" in scrub_pii_paths_and_tokens('FUSED_TOKEN="tok_unterm_4\nkeep_next_line')

    dict_scrubbed = scrub_value(
        {
            "FUSED_TOKEN": "plain_secret_6",
            " fused_token ": {"nested": [1, "secret_7"]},
            "Fused_Token": 987654321,
            "alice@example.com": "ok_val",
        }
    )
    assert dict_scrubbed["FUSED_TOKEN"] == "[REDACTED_TOKEN]"
    assert dict_scrubbed[" fused_token "] == "[REDACTED_TOKEN]"
    assert dict_scrubbed["Fused_Token"] == "[REDACTED_TOKEN]"
    assert "alice@example.com" not in dict_scrubbed
    assert dict_scrubbed["[REDACTED_EMAIL]"] == "ok_val"

    # F-027: apostrophe guard, cross-newline parity inversion, and dollar-quote parity inversion
    sql_cases = [
        ("Error: don't fail on 'AliceSecret'", "Error: don't fail on '?'"),
        ("a 'unclosed\nb 'AliceSecret'\nc", "a '?'\nb '?'\nc"),
        ("a 'unclosed\nb ' secret PII", "a '?'\nb '?'"),
        ("a 'unclosed\nb 'AS secret", "a '?'\nb '?'"),
        ("WHERE a = 'line1\nline2' AND b = 'ok'", "WHERE a = '?' AND b = '?'"),
        ("WHERE a = 'line1\n' AND b = 'ok'", "WHERE a = '?' AND b = '?'"),
        ("WHERE a = 'line1\nline2'AS full_name", "WHERE a = '?'AS full_name"),
        ("a 'unclosed\nb 'secret PII' c 'unclosed2", "a '?'\nb '?' c '?'"),
        ("a 'unclosed\nb ' secret PII' c 'unclosed2", "a '?'\nb '?' c '?'"),
        ("a $$unclosed\nb $$secret PII$$ c $$unclosed2", "a '?'\nb '?' c '?'"),
        ("a 'unclosed\nINFO: 'secret PII' and users' data", "a '?'\nINFO: '?' and users' data"),
        ("a 'unclosed\nINFO: don't touch 'secret'", "a '?'\nINFO: don't touch '?'"),
        ("a E'unclosed\nb ' AND secret\\' AND x = 'ok'", "a '?'\nb '?' AND x = '?'"),
        ("a 'unclosed\nb 'secret'AS alias", "a '?'\nb '?'AS alias"),
        ("SELECT $foo$secret$a$foo$, keep_col", "SELECT '?', keep_col"),
        ("SELECT $$$secret$$, keep_col", "SELECT '?', keep_col"),
        ("SELECT $$line1\nx$$ my_alias", "SELECT '?' my_alias"),
        ("a $$unclosed\nb $$$$ c", "a '?'\nb '?' c"),
        ("a $$unclosed\nb $$closed$$ c", "a '?'\nb '?' c"),
        ("a $$unclosed\nb $$also_unclosed", "a '?'\nb '?'"),
        ("a 'abc\n''\nKEEP", "a '?'\n'?'\nKEEP"),
        ("WHERE n = 'O\\'Brien' AND m = 'O''Brien'", "WHERE n = '?' AND m = '?'"),
    ]
    for raw_sql, expected_sql in sql_cases:
        assert redact_sql_literals(raw_sql) == expected_sql, f"raw={raw_sql!r}"

    # F-027: O(N) performance on 5,000 distinct unclosed $tag$ tokens
    many_tags = "\n".join(f"a $t{i}$secret_{i}" for i in range(5000))
    t0 = time.perf_counter()
    redacted_many = redact_sql_literals(many_tags)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert "secret_0" not in redacted_many
    assert "secret_4999" not in redacted_many


@pytest.mark.parametrize(
    ("raw_sql", "expected_sql"),
    [
        ("{'secret'}", "{'?'}"),
        ("|'secret'", "|'?'"),
        ("--\ny\r'secret'", "y\r'?'"),
        ("'\ny\rkeep", "'?'\ny\rkeep"),
        ("--\r\n'secret'", "'?'"),
        ("SELECT $ 'secret'", "SELECT $ '?'"),
        ("SELECT $a 'secret'", "SELECT $a '?'"),
        ("SELECT $a~ 'secret'", "SELECT $a~ '?'"),
        ("SELECT $_$secret$_$", "SELECT '?'"),
        ("SELECT $1$'secret'$1$", "SELECT $?$'?'$?$"),
        ("SELECT $~$'secret'$~$", "SELECT $~$'?'$~$"),
        ("SELECT $ä$ 'secret'", "SELECT $ä$ '?'"),
        ("a 'unclosed\nv ' FROM x", "a '?' FROM x"),
        ("a 'unclosed\nv '  FROM x", "a '?'  FROM x"),
        ("aa 'unclosed\nv ' FROM x", "aa '?' FROM x"),
        ("a 'unclosed\nv ')", "a '?')"),
        ("a 'unclosed\nv '  )", "a '?'  )"),
        ("a 'unclosed\nv '", "a '?'"),
        ("a 'unclosed\nv '   ", "a '?'"),
        ("a 'unclosed\nv' 'secret", "a '?'\nv' '?'"),
        ("a 'unclosed\nv'", "a '?'"),
        ("a 'unclosed\n E' foo", "a '?'\n '?'"),
        ("a 'unclosed\n xE'  foo", "a '?'  foo"),
        ("aa 'unclosed\nv 'AS secret", "aa '?'\nv '?'"),
        ("a 'unclosed\nE', \\' 'ok'", "a '?', \\'?'ok'"),
        ("a 'unclosed\nxE', \\' 'ok'", "a '?'\nxE', \\'?'ok'"),
        ("a 'unclosed\nE', \\'' 'ok'", "a '?'\n'?' '?'"),
        ("a 'unclosed\nE', x' 'ok'", "a '?'\n'?' '?'"),
        ("a 'unclosed\n' 's", "a '?'\n'?'s"),
        ("aa 'unclosed\n' 's\n'x", "aa '?'\n'?'s\n'?'"),
        ("a 'unclosed\nv'\n'secret", "a '?'\n'?'"),
        ("a 'unclosed\nv'\\'a 'ok'", "a '?'\\'?'ok'"),
        ("a 'unclosed\nv' O\\'Brien 'ok'", "a '?' O\\'?'ok'"),
        ("aa 'unclosed\nv' O\\'Brien 'ok'", "aa '?' O\\'?'ok'"),
        ("a 'unclosed\nv' O\\'", "a '?'\nv' O\\'?'"),
        ("a 'unclosed\nv' O\\'x", "a '?' O\\'?'"),
        ("a 'unclosed\nv' O\\' 'ok'", "a '?'\nv' O\\'?'ok'"),
        ("a 'unclosed\nv' '' 'ok'", "a '?' '?' '?'"),
        ("a 'unclosed\nv' ''", "a '?' '?'"),
        ("a 'unclosed\nv' ''''", "a '?' '?'"),
        ("a 'unclosed\nv' '''x", "a '?'\nv' '?'"),
        ("a 'unclosed\nv' don't", "a '?' don't"),
        ("aa 'unclosed\nv' don't", "aa '?' don't"),
        ("a 'unclosed\nv' don't 'x", "a '?'\nv' don't '?'"),
        ("a 'unclosed\nv' don'AS", "a '?'\nv' don'AS"),
        ("a 'unclosed\nv' x'bas", "a '?' '?'"),
        ("a 'unclosed\nv' x'", "a '?'\nv' '?'"),
        ("a 'unclosed\nv' x' 'y", "a '?' '?'y"),
        ("a 'unclosed\nv' ' 't", "a '?' '?'t"),
        ("a 'unclosed\nv' 't", "a '?'\nv' '?'"),
        ("a 'unclosed\nv' 'x E' \\'", "a '?' '?' \\'?'"),
        ("a 'unclosed\nv' E' \\'", "a '?' '?'"),
        ("a 'unclosed\nv' 'x yE' \\'", "a '?'\nv' '?' \\'?'"),
        ("a 'unclosed\nv' 'x' 'y' E' \\'", "a '?' '?' '?' '?'"),
    ],
)
def test_redact_sql_literals_cross_line_and_apostrophe_guards(raw_sql: str, expected_sql: str) -> None:
    """Verify cross-line quote closing, apostrophe guards, E-prefix escaping, and dollar-tag boundaries."""
    assert redact_sql_literals(raw_sql) == expected_sql


@pytest.mark.parametrize(
    ("raw_sql", "expected_sql"),
    [
        ("SELECT 'a''", "SELECT '?'"),
        ("a 'unclosed1\n''secret\nkeep", "a '?'\n'?'\nkeep"),
        ("a 'unclosed1\nv 'line2\nline3' keep", "a '?'\nv '?' keep"),
        ("SELECT '', keep", "SELECT '?', keep"),
        ("SELECT 'a''', keep", "SELECT '?', keep"),
        ("SELECT 'O\\'Brien', keep", "SELECT '?', keep"),
        ("SELECT 'O\\'", "SELECT '?'"),
        ("SELECT 'O\\'x", "SELECT '?'"),
        ("SELECT 'O\\' 'ok'", "SELECT '?' '?'"),
        ("SELECT 'O\\\\' 'ok'", "SELECT '?' '?'"),
        ("SELECT E'O\\' 'ok'", "SELECT '?'ok'"),
        ("SELECT  'O\\'Brien', keep", "SELECT  '?', keep"),
        ("a $$secret$$, keep", "a '?', keep"),
        ("a $$unclosed\nb\r\n$$ c", "a '?'\nb\r\n'?'"),
        ("a $$unclosed\r\nb $$ c", "a '?'\r\nb '?'"),
        ("a $$\r\n$$ c", "a '?'\r\n'?'"),
        ("$$a$$ $$b$$ $$c$$ $$d$$", "'?' '?' '?' '?'"),
        ("a $$unclosed\nb$$ $$c$$ $$d$$ $$e$$", "a '?' '?' '?' '?'"),
        ("a $$unclos\ned\n$$ x", "a '?'\ned\n'?'"),
        ("a $$unclosed\nb$$ $$secret$$", "a '?' '?'"),
        ("$$x$$ a $$unclosed\nb$$ $$s$$", "'?' a '?' '?'"),
        ("a $$unclosed\nb$$ $$s$$\n$$tail$$", "a '?' '?'\n'?'"),
        ("a $$unclosed\nb$$$$ c", "a '?'\nb'?' c"),
        ("a $$unclosed\nb$$ $$c", "a '?'\nb'?'c"),
        ("a $$unclosed\nb$$ $$$$ c", "a '?' '?' c"),
        ("a $$unclosed\nb$$ $$$$$ c", "a '?' '?'$ c"),
        ("'secret'x", "'?'x"),
        ("a'secret'", "a'secret'"),
        ("SELECT E'", "SELECT '?'"),
        ("SELECT E", "SELECT E"),
        (" E", "E"),
        ("  E", "E"),
        ("SELECT E'', keep", "SELECT '?', keep"),
        ('"a""b" \'secret\'', '"a""b" \'?\''),
        ("\"unclosed'secret'", "\"unclosed'secret'"),
        ("\"\" 'secret'", "\"\" '?'"),
        (" \"x\" 'secret'", "\"x\" '?'"),
        ('"a""" \'secret\'', '"a""" \'?\''),
        ('"a""', '"a""'),
        ('"a"', '"a"'),
        ('"a" "b" \'secret\'', '"a" "b" \'?\''),
        ('"abc""d" \'s\'', '"abc""d" \'?\''),
        ("\"a\"'s'", "\"a\"'?'"),
        ("\"ab\"'s'", "\"ab\"'?'"),
        ("\"a\" 's'", "\"a\" '?'"),
        ("SELECT -1", "SELECT -?"),
        ("SELECT /-1", "SELECT /-?"),
        ("SELECT 1 -", "SELECT ? -"),
        ("SELECT --", "SELECT"),
        ("--", ""),
        (" --", ""),
        ("SELECT 1 - 2", "SELECT ? - ?"),
        ("--\n'secret'", "'?'"),
        ("\n--\n'secret'", "'?'"),
        ("x\n--\n'secret'", "x\n \n'?'"),
        ("xx\n--\n'secret'", "xx\n \n'?'"),
        ("SELECT * FROM t", "SELECT * FROM t"),
        ("SELECT 0*1", "SELECT ?*?"),
        ("SELECT 1/", "SELECT ?/"),
        ("SELECT /*", "SELECT"),
        ("/*a*/'s'", "'?'"),
        (" /*a*/'s'", "'?'"),
        ("SELECT 1/2", "SELECT ?/?"),
        ("SELECT /*/ 'secret'", "SELECT"),
        ("/**/ 'secret'", "'?'"),
        ("*/ /*x*/ 's'", "*/   '?'"),
        (" */ /*x*/ 's'", "*/   '?'"),
        ("  */ /*x*/ 's'", "*/   '?'"),
        ("/*ab*/'s'", "'?'"),
        ("/*unclosed", ""),
        ("123", "?"),
        ("a1", "a1"),
        (" 123", "?"),
        ("x  a1", "x  a1"),
        ("123a", "123a"),
    ],
)
def test_redact_sql_literals_quotes_comments_numbers_and_idents(raw_sql: str, expected_sql: str) -> None:
    """Verify single/dollar quotes, quoted identifiers, comments, and numeric boundary redaction."""
    assert redact_sql_literals(raw_sql) == expected_sql


def test_redact_sql_literals_long_eof_boundaries_and_jl_diag() -> None:
    """Verify >256 integer-identity boundaries at EOF and _jl token/backslash/CR behavior."""
    pad = "x" * 260
    assert redact_sql_literals(f"a {pad}$") == f"a {pad}$"
    assert redact_sql_literals(f"a 'unclosed\n{'b' * 260} '") == "a '?'"
    assert redact_sql_literals(f"a 'unclosed\n{'b' * 260} '   ") == "a '?'"
    assert redact_sql_literals(f"a 'unclosed\n{' ' * 260}' from") == "a '?' from"
    assert redact_sql_literals(f"a 'unclosed\n{pad}b'") == "a '?'"
    assert redact_sql_literals(f"a 'unclosed\nv' {pad} 'ok'") == f"a '?' {pad} '?'"
    assert redact_sql_literals("$$x$$ " * 130 + "$$tail") == "'?' " * 130 + "'?'"
    assert redact_sql_literals(f"a $$unclosed\n{pad}b$$$$ c") == f"a '?'\n{pad}b'?' c"
    assert redact_sql_literals(f"{pad} 123") == f"{pad} ?"

    assert _jl("'secret'") == "'?'"
    assert _jl('{"message": "ok"}', "") == '{"message":"ok"}'
    assert _jl('{"message": "ok"}\r') == '{"message":"ok"}\r'
    assert _jl(r"err C:\Users\Alice\a.csv") == r"err C:\Users\<REDACTED_USER>\a.csv"
    assert _jl(r"err C:\\Users\\Alice\\a.csv") == r"err C:\\Users\\<REDACTED_USER>\\a.csv"


@pytest.mark.parametrize(
    ("raw_sql", "expected_sql"),
    [
        ("a 'unclosed\n ' order by x", "a '?' order by x"),
        ("x--\r\n'secret'", "x \r\n'?'"),
        (" '\nae' \\' 'ok'", "'?'\nae' \\'?'ok'"),
        ("a 'unclosed\n' AND 's", "a '?'\n'?'s"),
        ("aa 'unclosed\n' AND 's", "aa '?'\n'?'s"),
        ("a 'unclosed\nv ' \\", "a '?'\nv '?'"),
        ("'uu\nv'    'ok'", "'?'    '?'"),
        ("a 'u\nE'    '' \\' 's", "a '?'\n'?'s"),
        ("a 'u\nv'  don'as 'x", "a '?'  don'as '?'"),
        ("a 'u\nv' '1' 'x E' \\' 's", "a '?'\nv' '?' '?' \\'?'s"),
        ("a 'u\nv' 'a E'\\' ", "a '?' '?'\\'?'"),
        ("SELECT 'secret\\", "SELECT '?'"),
        ("'a\\'", "'?'"),
        ("$$a$$ $$b\n$$ AND $$c", "'?' '?'\n'?'c"),
        ("$$a$$ $$b\n$$ AND $$c$$ keep", "'?' '?' AND '?' keep"),
    ],
)
def test_redact_sql_literals_closing_keywords_escapes_and_dollar_cursors(raw_sql: str, expected_sql: str) -> None:
    """Verify closing SQL keywords, CR comments, backslash/apostrophe/E-prefix edges, and multi-tag dollar cursors."""
    assert redact_sql_literals(raw_sql) == expected_sql


def test_cache_generation_and_problem_unknown_status() -> None:
    """Verify get_cache_generation counters and FuseProblemError fallback title for unknown HTTP status codes."""
    from fused_engine.errors import FuseProblemError

    invalidate_cache_sync()
    g0, ns0 = get_cache_generation()
    assert ns0 == 0
    invalidate_cache_sync("obs_gen_ns")
    g1, ns1 = get_cache_generation()
    assert g1 == g0
    assert ns1 == 1
    invalidate_cache_sync()
    g2, ns2 = get_cache_generation()
    assert g2 == g0 + 1
    assert ns2 == 0

    err = FuseProblemError(599, "custom non-standard status")
    assert err.status_code == 599
    assert err.title == "HTTP Error"
    assert err.code == "FUSE_ERROR"
