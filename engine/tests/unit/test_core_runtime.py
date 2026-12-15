"""Unit tests for core runtime: P-15 <1.8s cold-start & <=200MB RSS, S-19 UTC Z/PII logging, sqlutil guards, and MemoryGovernor."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import errno
import faulthandler
import gc
import importlib
import io
import json
import logging
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import duckdb
import httpx
import psutil
import pytest
import uvicorn
from fastapi.testclient import TestClient

import fused_engine.__main__ as main_mod
import fused_engine.app as app_mod
import fused_engine.logging as flog
import fused_engine.sqlutil as su
from fused_engine.__main__ import SidecarServer, build_parser, parse_host, parse_port
from fused_engine.api import responses as api_responses
from fused_engine.api.deps import get_optional_store, set_active_store
from fused_engine.app import create_app
from fused_engine.governor import (
    LOW_MEMORY_THRESHOLD_BYTES,
    MIN_DUCKDB_MEMORY_BYTES,
    CalibrationResult,
    MemoryGovernor,
    MemoryInfo,
    SystemResources,
)
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from collections.abc import Iterator

    from starlette.types import Message, Scope

_MAX_WARMED_RSS_BYTES = 200 * 1024 * 1024


@pytest.fixture(autouse=True)
def _clean_log_ctx() -> Iterator[None]:
    flog.clear_context_vars()
    yield
    flog.clear_context_vars()


def _boot_and_shutdown_sidecar(tmp_path: Path) -> tuple[float, dict[str, object], int, int]:
    """Spawn real sidecar on --port 0, measure FUSED_READY latency, await full warmup, measure RSS, and shut down."""
    token = "p15-cold-boot-test-token"
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("COV_CORE_")}
    env = {
        **base_env,
        "PYTHONUTF8": "1",
        "FUSED_TOKEN": token,
        "FUSED_DATA_DIR": str(tmp_path / "boot_data"),
        "FUSE_LOG_DIR": str(tmp_path / "boot_logs"),
    }
    t_boot = time.perf_counter()
    sidecar = subprocess.Popen(
        [sys.executable, "-m", "fused_engine", "--port", "0", "--log-level", "warning"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )
    watchdog = threading.Timer(20.0, sidecar.kill)
    watchdog.daemon = True
    watchdog.start()
    try:
        assert sidecar.stdout is not None
        ready_line = ""
        while line := sidecar.stdout.readline():
            if line.startswith("FUSED_READY "):
                ready_line = line
                break
        ready_s = time.perf_counter() - t_boot
        if not ready_line:
            err_out = sidecar.stderr.read() if sidecar.stderr is not None else ""
            raise AssertionError(f"Sidecar exited before FUSED_READY (rc={sidecar.poll()}): {err_out}")
        payload: dict[str, object] = json.loads(ready_line.removeprefix("FUSED_READY ").strip())
        port = int(str(payload["port"]))
        pid = int(str(payload.get("pid") or sidecar.pid))
        auth_headers = {"Authorization": f"Bearer {token}"}
        warmup_resp = httpx.get(
            f"http://127.0.0.1:{port}/api/v1/comparisons/palette", headers=auth_headers, timeout=10.0
        )
        assert warmup_resp.status_code == 200
        warmed_rss = psutil.Process(pid).memory_info().rss
        resp = httpx.post(f"http://127.0.0.1:{port}/api/v1/system/shutdown", headers=auth_headers, timeout=5.0)
        assert resp.status_code == 200
        assert resp.json()["status"] == "shutting_down"
        exit_code = sidecar.wait(timeout=10.0)
        return ready_s, payload, warmed_rss, exit_code
    finally:
        watchdog.cancel()
        if sidecar.poll() is None:
            sidecar.kill()
            sidecar.wait(timeout=5.0)
        if sidecar.stdout is not None:
            sidecar.stdout.close()
        if sidecar.stderr is not None:
            sidecar.stderr.close()


def test_memory_governor_resources_and_limits() -> None:
    """Verify MemoryGovernor constants, CPU/RSS/DuckDB/system resources, and thread/memory clamping."""
    assert LOW_MEMORY_THRESHOLD_BYTES == 600 * 1024 * 1024
    assert MIN_DUCKDB_MEMORY_BYTES == 256 * 1024 * 1024
    sr_cls: Any = SystemResources
    assert sr_cls(1.0, 2, 3, 4, 5, 6).process_rss_bytes == 0

    gov = MemoryGovernor()
    with patch.object(psutil, "virtual_memory", side_effect=OSError("vm fail")):
        assert gov.get_memory_info() == MemoryInfo(8 << 30, 4 << 30)
    with patch.object(psutil, "cpu_percent", side_effect=[-5.0, 105.0, 42.36]) as cpu_mock:
        assert gov.get_cpu_percent() == 0.0
        assert gov.get_cpu_percent() == 100.0
        assert gov.get_cpu_percent() == 42.4
        cpu_mock.assert_called_with(interval=None)
    with patch.object(psutil, "Process", side_effect=RuntimeError("no proc")):
        assert gov.get_process_rss_bytes() == 0
    assert gov.get_duckdb_memory_usage(None) == 0

    bad_con = MagicMock()
    bad_con.execute.return_value.fetchone.side_effect = [None, (None,), (4096,)]
    assert gov.get_duckdb_memory_usage(bad_con) == 0
    assert gov.get_duckdb_memory_usage(bad_con) == 0
    assert gov.get_duckdb_memory_usage(bad_con) == 4096
    bad_con.execute.side_effect = RuntimeError("db err")
    assert gov.get_duckdb_memory_usage(bad_con) == 0

    with (
        patch.object(gov, "get_memory_info", return_value=MemoryInfo(1000, 300)),
        patch.object(gov, "get_duckdb_memory_usage", return_value=50),
        patch.object(gov, "calculate_duckdb_memory_limit", return_value=400),
        patch.object(gov, "get_process_rss_bytes", return_value=200),
        patch.object(gov, "get_cpu_percent", return_value=12.5),
    ):
        assert gov.get_system_resources(bad_con) == sr_cls(12.5, 1000, 700, 300, 50, 400, 200)
    with patch.object(gov, "get_memory_info", return_value=MemoryInfo(100, 300)):
        assert gov.get_system_resources(None).ram_used_bytes == 0

    with patch.object(gov, "get_memory_info", return_value=MemoryInfo(8 << 30, 512)):
        assert gov.is_low_memory(512) is False
        assert gov.is_low_memory(513) is True
    assert MemoryGovernor(override_mem_limit=0).calculate_duckdb_memory_limit() == MIN_DUCKDB_MEMORY_BYTES
    assert MemoryGovernor(override_mem_limit=512 << 20).calculate_duckdb_memory_limit() == 512 << 20
    with patch.object(gov, "get_memory_info", return_value=MemoryInfo(2 << 30, 2 << 30)):
        assert gov.calculate_duckdb_memory_limit() == (2 << 30) - (1536 << 20)
    with patch("os.cpu_count", return_value=None):
        assert MemoryGovernor(override_mem_limit=16 << 30).calculate_threads() == 1
        assert MemoryGovernor(override_threads=0).calculate_threads() == 1
    assert gov.format_bytes_for_duckdb((1 << 30) - 1) == "1023MiB"
    assert gov.format_bytes_for_duckdb(3 << 29) == "1.50GiB"


def test_memory_governor_calibration_and_disk_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MemoryGovernor hardware calibration caching/clamping and disk spill fallback boundaries."""
    import fused_engine.governor as gov_mod

    gov = MemoryGovernor()
    cal_cls: Any = CalibrationResult
    monkeypatch.setattr(MemoryGovernor, "_cal", None)
    with patch.object(gov_mod, "perf_counter", side_effect=[10.0, 10.0]):
        c_fast: Any = gov.calibrate_hardware(sample_pairs=500)
        assert type(c_fast) is cal_cls
        assert (c_fast.pairs_per_sec, c_fast.bytes_per_pair, c_fast.duration_ms) == (5_000_000.0, 48.0, 0.1)
        assert c_fast.calibrated_at.endswith("Z")
        assert len(c_fast.calibrated_at) == 20
        assert gov.calibrate_hardware() is c_fast
    with patch.object(gov_mod, "perf_counter", side_effect=[10.0, 10.05]):
        assert gov.calibrate_hardware(sample_pairs=500, force=True).pairs_per_sec == 20_000.0
    with patch.object(gov_mod, "perf_counter", side_effect=[10.0, 20.0]):
        c_slow: Any = gov.calibrate_hardware(sample_pairs=1000, force=True)
        assert (c_slow.pairs_per_sec, c_slow.duration_ms) == (5000.0, 10_000.0)
    with patch.object(gov_mod, "perf_counter", side_effect=[10.0, 11.0]):
        assert gov.calibrate_hardware(force=True).pairs_per_sec == 10_000.0
    with patch.object(gov_mod, "perf_counter", side_effect=[10.0, 10.001234]):
        c_round: Any = gov.calibrate_hardware(force=True)
        assert c_round.duration_ms == 1.23
    cal_con = duckdb.connect(":memory:")
    try:
        with patch.object(gov_mod, "perf_counter", side_effect=[10.0, 11.0]):
            c_ext: Any = gov.calibrate_hardware(con=cal_con, sample_pairs=10_000)
            assert c_ext.pairs_per_sec == 10_000.0
            assert MemoryGovernor._cal is c_round
        assert cal_con.execute("SELECT 1").fetchone() == (1,)
    finally:
        cal_con.close()

    assert gov.get_disk_free_bytes(str(tmp_path / "missing" / "nested")) > 0
    with patch.object(shutil, "disk_usage", side_effect=OSError("disk err")):
        assert gov.get_disk_free_bytes(str(tmp_path)) == 10 << 30
    tp, fb = tmp_path / "temp_dir", Path(tempfile.gettempdir()) / "fused_temp"
    with patch.object(gov, "get_disk_free_bytes", side_effect=[3 << 30, 80 << 30]):
        assert gov.resolve_temp_directory(tp, 1 << 30) == (tp, 1 << 30)
    with patch.object(gov, "get_disk_free_bytes", side_effect=[1 << 30, 1 << 30]):
        assert gov.resolve_temp_directory(tp, 1 << 30) == (tp, 256 << 20)
    with patch.object(gov, "get_disk_free_bytes", side_effect=[1 << 30, 6 << 30]):
        assert gov.resolve_temp_directory(tp, 1 << 30) == (fb, 4 << 30)
    with patch.object(gov, "get_disk_free_bytes", side_effect=[3 << 29, 4 << 30]):
        assert gov.resolve_temp_directory(tp) == (fb, 2 << 30)
    with patch.object(gov, "get_disk_free_bytes", side_effect=[3 << 30, 80 << 30]):
        assert gov.resolve_temp_directory(tp, 2 << 30) == (fb, 78 << 30)
    with patch.object(gov, "get_disk_free_bytes", side_effect=[1 << 30, 512 << 20]):
        assert gov.resolve_temp_directory(tp, 0) == (tp, 256 << 20)
    with patch.object(gov, "get_disk_free_bytes", side_effect=[5 << 30, 8 << 30]):
        assert gov.resolve_temp_directory(tp, 1 << 30) == (tp, 3 << 30)


@pytest.mark.cold_start
def test_p15_cold_start_fast_boot_deferred_warmup_and_rss_cap(tmp_path: Path) -> None:
    """Verify P-15 < 1.8s sidecar cold-start, deferred heavy imports, and NFR-P6 <= 200 MB post-warmup RSS."""
    assert parse_port("0") == 0
    assert parse_port("8080") == 8080
    assert parse_host("127.0.0.1") == "127.0.0.1"
    assert parse_host("::1") == "::1"
    assert parse_host("[::1]") == "::1"
    assert parse_host("LOCALHOST") == "localhost"
    for bad_port in ("-1", "70000", "abc"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_port(bad_port)
    for bad_host in ("", "0.0.0.0", "::", "192.168.1.1", "example.com"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_host(bad_host)
    args = build_parser().parse_args(["--port", "0", "--log-level", "warning"])
    assert (args.port, args.host, args.log_level) == (0, "127.0.0.1", "warning")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--token", "secret"])

    app_deferred = create_app(defer_warmup=True)
    assert app_deferred.state.warmup_complete.is_set() is False
    assert app_deferred.state.routers_mounted is False

    probe = "import sys, time; t0 = time.perf_counter(); import fused_engine.__main__; dt = time.perf_counter() - t0; heavy = [m for m in ('duckdb', 'splink', 'pyarrow', 'sqlglot', 'igraph') if m in sys.modules]; print(f'{dt:.4f}|{len(heavy)}|{heavy}')"
    t0 = time.perf_counter()
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("COV_CORE_")}
    proc = subprocess.run([sys.executable, "-c", probe], env=clean_env, capture_output=True, text=True, check=True)
    wall_s = time.perf_counter() - t0
    import_s_str, heavy_cnt_str, heavy_repr = proc.stdout.strip().split("|", 2)
    assert int(heavy_cnt_str) == 0, f"Heavy modules imported before FUSED_READY: {heavy_repr}"
    assert float(import_s_str) < 1.8
    assert wall_s < 1.8

    ready_s, ready_payload, warmed_rss, exit_code = _boot_and_shutdown_sidecar(tmp_path)
    assert int(str(ready_payload["port"])) > 0
    assert exit_code == 0
    assert ready_s < 1.8, f"Sidecar FUSED_READY took {ready_s:.3f}s (>= 1.8s)"
    assert warmed_rss <= _MAX_WARMED_RSS_BYTES, f"Post-warmup RSS {warmed_rss / (1024 * 1024):.1f} MB > 200 MB"


@pytest.mark.asyncio
async def test_s19_utc_z_correlation_stdout_purity_and_middleware(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify S-19 UTC Z timestamps, [job_id=...] formatting, stdout purity for FUSED_READY, and LogContextMiddleware."""
    flog.bind_context_vars(job_id="job-abc", step="block")
    assert flog.get_context_vars() == {"job_id": "job-abc", "step": "block"}
    flog.unbind_context_vars("step")
    assert flog.get_context_vars() == {"job_id": "job-abc"}

    rec = logging.LogRecord("fused.t", logging.ERROR, __file__, 10, "Fail: %d", (1,), None)
    assert flog.JobContextFilter().filter(rec) is True
    assert getattr(rec, "utc_timestamp", "").endswith("Z")

    parsed = json.loads(flog.JSONLogFormatter().format(rec))
    assert parsed["job_id"] == "job-abc"
    assert parsed["timestamp"].endswith("Z")
    con_line = flog.ConsoleStderrFormatter().format(rec)
    assert "[error]" in con_line
    assert "[job_id=job-abc]" in con_line

    flog.configure_logging(log_path=tmp_path / "engine.log", max_bytes=400, backup_count=2)
    assert any(isinstance(h, RotatingFileHandler) for h in logging.getLogger().handlers)

    handler = flog._DynamicStderrHandler()
    handler.setFormatter(flog.ConsoleStderrFormatter())
    rec2 = logging.LogRecord("fused.t", logging.INFO, __file__, 1, "stderr-only", (), None)
    flog.JobContextFilter().filter(rec2)
    old_out = sys.stdout
    fake_out = io.StringIO()
    sys.stdout = fake_out
    try:
        handler.emit(rec2)
    finally:
        sys.stdout = old_out
    assert fake_out.getvalue() == ""
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "stderr-only" in cap.err

    flog.configure_logging(log_path=None, log_level="trace")
    assert logging.getLogger().level == 5
    flog.configure_logging(log_path=None, log_level="info")

    seen: dict[str, object] = {}
    sent: list[Message] = []

    async def _inner(scope: Scope, receive: object, send: object) -> None:
        del scope, receive
        nonlocal seen
        seen = flog.get_context_vars()
        await send({"type": "http.response.start", "status": 200, "headers": []})  # type: ignore[operator]
        await send({"type": "http.response.body", "body": b"ok"})  # type: ignore[operator]

    async def _recv() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _snd(m: Message) -> None:
        sent.append(m)

    sc: Scope = {"type": "http", "method": "GET", "path": "/health", "headers": [(b"x-request-id", b"r-42")]}
    await flog.LogContextMiddleware(app=_inner)(sc, _recv, _snd)
    assert seen == {"request_id": "r-42"}
    assert dict(sent[0]["headers"]).get(b"x-request-id") == b"r-42"


def test_s19_sql_and_structured_pii_scrubbing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SQL literal redaction and structured/exception PII scrubbing across formatters."""
    monkeypatch.setenv("FUSED_TOKEN", "tok_secret_99")
    monkeypatch.setenv("USERNAME", "AliceUser")
    redacted = flog.redact_sql_literals("SELECT x FROM t WHERE ssn = '999-88-7777' AND pay > 150000")
    assert "999-88-7777" not in redacted
    assert "150000" not in redacted
    fb_redacted = flog.redact_sql_literals("SELECT $$AliceSecret$$, $tag$BobSecret$tag$ FROM (")
    assert "AliceSecret" not in fb_redacted
    assert "BobSecret" not in fb_redacted
    assert "AliceSecret" not in flog.redact_sql_literals("SELECT '$$', $$AliceSecret$$ FROM (")
    for q_sql in (
        "SELECT x FROM t WHERE a = E'Alice\\'s Secret' -- comment AliceSecret 999-88-7777\n/* block BobSecret */",
        "SELECT E'Alice\\'s Secret', N'BobSecret' -- comment CarolSecret\n/* block DaveSecret */ FROM (",
        "-- standalone comment AliceSecret 999-88-7777",
        "LOAD '/opt/secret_ext.duckdb_extension'",
        "CREATE SECRET s (TYPE S3, SECRET 'SuperSecretKey999', EXPIRES 1.5e5)",
        "SELECT \"col_42\" FROM 'secret_customers.parquet'",
    ):
        r_sql = flog.redact_sql_literals(q_sql)
        assert all(
            s not in r_sql
            for s in (
                "Alice",
                "BobSecret",
                "CarolSecret",
                "DaveSecret",
                "999-88-7777",
                "secret_ext",
                "SuperSecretKey",
                "1.5e5",
                "secret_customers",
            )
        )
    assert '"col_42"' in flog.redact_sql_literals("SELECT \"col_42\" FROM 'secret_customers.parquet'")
    win_sql = r"SELECT x FROM t WHERE dir = 'C:\temp\' AND n = N'D:\nat\' AND e = E'Alice\'s\\' AND s = 'BobSecret'"
    assert flog.redact_sql_literals(win_sql) == "SELECT x FROM t WHERE dir = '?' AND n = '?' AND e = '?' AND s = '?'"

    flog.bind_context_vars(ctx_path=r"C:\Users\AliceUser\ctx.csv", ctx_tok="Bearer tok_secret_99")
    rec_pii = logging.getLogger("fused.t").makeRecord(
        "fused.t",
        logging.WARNING,
        __file__,
        12,
        "op ok",
        (),
        None,
        extra={
            "structured_data": {
                "sd_email": "alice@b.com",
                "sd_nested": [r"C:\Users\AliceUser\sd.csv", "tok_secret_99"],
                "cnt": 3,
            }
        },
    )
    flog.JobContextFilter().filter(rec_pii)
    j_line = flog.JSONLogFormatter().format(rec_pii)
    c_line = flog.ConsoleStderrFormatter().format(rec_pii)
    assert all(s not in j_line and s not in c_line for s in ("AliceUser", "tok_secret_99", "alice@b.com"))
    assert json.loads(j_line)["cnt"] == 3

    monkeypatch.setenv("USERPROFILE", r"C:\Users\AliceProfile")
    try:
        raise ValueError(r"err C:\Users\AliceProfile\secret.csv tok_secret_99 alice@b.com")
    except ValueError:
        exc_tuple = sys.exc_info()
    rec_exc = logging.LogRecord("fused.t", logging.ERROR, __file__, 20, "failed", (), exc_tuple)
    flog.JobContextFilter().filter(rec_exc)
    j_exc = flog.JSONLogFormatter().format(rec_exc)
    c_exc = flog.ConsoleStderrFormatter().format(rec_exc)
    assert all(m in j_exc and m in c_exc for m in ("<REDACTED_USER_HOME>", "[REDACTED_TOKEN]", "[REDACTED_EMAIL]"))
    assert all(s not in j_exc and s not in c_exc for s in ("AliceProfile", "tok_secret_99", "alice@b.com"))

    rec_exc_text = logging.LogRecord("fused.t", logging.ERROR, __file__, 21, "failed", (), None)
    rec_exc_text.exc_text = r"Traceback: C:\Users\AliceProfile\tb.csv tok_secret_99 alice@b.com"
    flog.JobContextFilter().filter(rec_exc_text)
    j_exc_text = flog.JSONLogFormatter().format(rec_exc_text)
    assert all(m in j_exc_text for m in ("<REDACTED_USER_HOME>", "[REDACTED_TOKEN]", "[REDACTED_EMAIL]"))
    assert all(s not in j_exc_text for s in ("AliceProfile", "tok_secret_99", "alice@b.com"))

    flog.clear_context_vars()
    scrubbed = flog.scrub_pii_paths_and_tokens(r"Bearer tok_secret_99 C:\Users\AliceUser\a.csv a@b.com")
    assert all(s not in scrubbed for s in ("tok_secret_99", "AliceUser", "a@b.com"))
    monkeypatch.delenv("FUSED_TOKEN", raising=False)
    for raw_tok in ('FUSED_TOKEN="q secret 1"', "FUSED_TOKEN='q secret 2'", "FUSED_TOKEN: rotated_tok"):
        red = flog.scrub_pii_paths_and_tokens(raw_tok)
        assert "FUSED_TOKEN=[REDACTED_TOKEN]" in red
        assert "secret" not in red
        assert "rotated_tok" not in red


def test_sqlutil_readonly_guards_and_where_clauses() -> None:
    """Verify sqlutil identifier escaping/unquoting, open_ephemeral_duckdb, is_explain_analyze, and read-only SQL / WHERE AST guards."""
    assert su.escape_identifier('u"c') == '"u""c"'
    assert su.unquote_identifier('"a""b"') == 'a"b'
    assert su.unquote_identifier("`a``b`") == "a`b"
    assert su.sql_str("O'Connor") == "'O''Connor'"
    assert su.sql_str(None) == "NULL"
    assert su.is_explain_analyze("EXPLAIN ANALYZE SELECT 1") is True
    assert su.is_explain_analyze("-- lead\n/* blk */ EXPLAIN (ANALYZE, FORMAT JSON) SELECT 1") is True
    assert su.is_explain_analyze("EXPLAIN SELECT 1") is False
    assert su.is_explain_analyze("SELECT 1") is False
    with su.open_ephemeral_duckdb() as eph:
        eph_flags = dict(
            eph.execute(
                "SELECT name, value FROM duckdb_settings() WHERE name IN ('autoinstall_known_extensions', 'autoload_known_extensions', 'allow_community_extensions')"
            ).fetchall()
        )
        assert eph_flags == {
            "autoinstall_known_extensions": "false",
            "autoload_known_extensions": "false",
            "allow_community_extensions": "false",
        }
    for bad_id in ("", "   ", "a\x00b"):
        with pytest.raises(ValueError, match="Invalid SQL identifier"):
            su.escape_identifier(bad_id)
    with pytest.raises(ValueError, match="NUL"):
        su.sql_str("x\x00y")

    for ok_q in (
        "SELECT id, name FROM users WHERE age > 21 LIMIT 50",
        "SELECT * FROM main.people",
        'SELECT * FROM "table"',
        "EXPLAIN ANALYZE SELECT 1",
        "SELECT $$a; b$$",
        "SELECT $tag$a; b$tag$",
        "SELECT E'a;b'",
        "SELECT 1 INTERSECT SELECT 1",
        "SELECT 1 EXCEPT SELECT 2",
        "SUMMARIZE users",
        "DESCRIBE users",
        "EXPLAIN -- cr comment\rSELECT 1",
        "EXPLAIN /* outer /* inner */ */ SELECT 1",
        "SELECT $ä$a; b$ä$",
    ):
        su.validate_read_only_sql(ok_q)

    bad_queries = (
        "",
        "SELECT 1; DROP TABLE u;",
        "DROP TABLE u",
        "INSERT INTO u VALUES (1)",
        "ATTACH 'o.db' AS o",
        "COPY u TO 'o.csv'",
        "PRAGMA memory_limit='1G'",
        "SELECT * FROM 'd.parquet'",
        "SELECT * FROM foo.parquet",
        "SELECT * FROM secret.jsonl",
        "SELECT * FROM secret.ddb",
        "SELECT * FROM secret.csv.gz",
        "SELECT * FROM secret.csv.zst",
        "SELECT * FROM secret.parquet.gz",
        'SELECT * FROM "secret"."csv"."gz"',
        "SELECT * FROM (TABLE 'secret.parquet')",
        'SELECT * FROM (TABLE "secret.parquet")',
        "DESCRIBE (TABLE 'secret.parquet')",
        "SUMMARIZE (TABLE 'secret.parquet')",
        "TABLE 'secret.parquet'",
        "WITH c AS (TABLE 'secret.parquet') SELECT * FROM c",
        'WITH c AS (TABLE "secret.parquet") SELECT * FROM c',
        'SELECT (TABLE "secret.parquet")',
        "SUMMARIZE 'foo.parquet'",
        "SUMMARIZE foo.parquet",
        'SUMMARIZE "foo"."parquet"',
        "SUMMARIZE secret.jsonl",
        "SUMMARIZE $$foo.parquet$$",
        "SUMMARIZE TABLE 'foo.csv'",
        "SUMMARIZE TABLE $t$foo.csv$t$",
        "DESCRIBE 'foo.parquet'",
        "DESCRIBE foo.parquet",
        "DESCRIBE secret.csv.gz",
        "EXPLAIN SUMMARIZE 'foo.parquet'",
        "SELECT * FROM read_parquet('x.parquet')",
        "SELECT * FROM \"read_parquet\"('x.parquet')",
        "SELECT * FROM main.\"read_parquet\"('x.parquet')",
        "SELECT \"getenv\"('FUSED_TOKEN')",
        "SELECT * FROM read_csv_auto('x.csv')",
        "SELECT * FROM sqlite_scan('x.db','t')",
        "SELECT * FROM read_xlsx('w.xlsx')",
        "SELECT * FROM duckdb_logs_parsed()",
        "SELECT write_log('warn', 'x')",
        "SELECT truncate_duckdb_logs()",
        "SELECT * FROM read_avro('x.avro')",
        "SELECT * FROM avro_scan('x.avro')",
        "SELECT * FROM arrow_scan(0, 0, 0)",
        "SELECT * FROM arrow_scan_dumb(0, 0, 0)",
        "SELECT * FROM pandas_scan('df')",
        "SELECT * FROM sqlite_query('x.db', 'SELECT 1')",
        "SELECT * FROM postgres_query('db', 'SELECT 1')",
        "SELECT * FROM mysql_query('db', 'SELECT 1')",
        "SELECT * FROM postgres_execute('db', 'DROP TABLE u')",
        "SELECT * FROM mysql_execute('db', 'DROP TABLE u')",
        "SELECT * FROM duckdb_temporary_files()",
        "SELECT * FROM duckdb_external_file_cache()",
        "SELECT * FROM duckdb_views()",
        "SELECT * FROM duckdb_settings()",
        "SELECT * FROM duckdb_extensions()",
        "SELECT current_setting('temp_directory')",
        "SELECT $tag$x$TAG$; DROP TABLE u",
        "MERGE INTO a USING b ON a.id = b.id WHEN MATCHED THEN DELETE",
        "SELECT 1 AS a INTO pwned_into",
        "EXPLAIN ANALYZE SELECT 1 AS a INTO pwned_into",
        "SELECT 1 /* unclosed block comment",
        "SELECT 1\x00",
        "SELECT $tag$" + ("x" * 100_000),
        "SELECT $_$" + ("$_$" * 20_000),
    )
    for bad_q in bad_queries:
        with pytest.raises(su.ReadOnlySQLViolationError):
            su.validate_read_only_sql(bad_q)

    for ok_w in (
        "age >= 18 AND status = 'active'",
        "(age >= 18 OR vip = true) AND status IS NOT NULL",
        "x = $$--$$",
        "x = $tag$; --$tag$",
        r"x = E'a;b' AND y = e'c--d'",
    ):
        su.validate_where_clause(ok_w)
    for bad_w in (
        "",
        "1=1; DROP TABLE u",
        "id IN (SELECT id FROM read_parquet('s.parquet'))",
        "1=0 UNION ALL SELECT 1",
        "1=0 INTERSECT SELECT 1",
        "1=0 EXCEPT SELECT 1",
        "1=1 LIMIT 0",
        "1=1 -- trailing",
        r"1=0 OR x = E'\'' --'",
        r"1=0 OR x = e'\'' --'",
        r"1=0 OR x = E'\''; DROP TABLE u",
        "1=1 AND EXISTS (SELECT 1 FROM (TABLE 'secret.parquet'))",
        "getenv('FUSED_TOKEN') = 'x'",
        "current_setting('temp_directory') = 'x'",
        "1=1) AND (1=1",
        "1=1) UNION ALL SELECT (1=1",
        "1=1) LIMIT 1 --",
        "/* $$ */ 1=1 -- $$",
        "/* ' */ 1=1 -- '",
        "1=1 /* unclosed",
        "id = 1 OR '' = $ä$'$ä$ -- '",
        "1=1 -- \x00\n OR 1=1",
    ):
        with pytest.raises(su.ReadOnlySQLViolationError):
            su.validate_where_clause(bad_w)


def test_sqlutil_arrow_paging_provenance_and_or_split() -> None:
    """Verify CustomORJSONResponse >53-bit ints, fetch_arrow_page decimals/hugeints/intervals, and deterministic seeds."""
    resp_cls = getattr(api_responses, "ORJSONResponse", api_responses.CustomORJSONResponse)
    big_doc = json.loads(resp_cls(content=None).render({"u64": (1 << 60) + 7, "small": 42, "max_safe": (1 << 53) - 1}))
    assert big_doc == {"u64": "1152921504606846983", "small": 42, "max_safe": (1 << 53) - 1}
    assert isinstance(big_doc["u64"], str)
    assert type(big_doc["small"]) is int
    assert type(big_doc["max_safe"]) is int

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE it (id BIGINT, d0 DECIMAL(18,0), d2 DECIMAL(18,2)); INSERT INTO it VALUES (1, 99, 12.34)"
        )
        cols, rows = su.fetch_arrow_page(con, "SELECT id, d0, d2 FROM it")
        assert cols == ["id", "d0", "d2"]
        assert rows[0]["d0"] == 99
        assert isinstance(rows[0]["d0"], int)
        h_cols, h_rows = su.fetch_arrow_page(
            con,
            "SELECT 170141183460469231731687303715884105727::HUGEINT AS h, 12345678901234567890123456789::DECIMAL(38,0) AS d38",
        )
        assert h_cols == ["h", "d38"]
        assert h_rows[0]["h"] == "170141183460469231731687303715884105727"
        assert isinstance(h_rows[0]["h"], str)
        assert h_rows[0]["d38"] == "12345678901234567890123456789"
        assert isinstance(h_rows[0]["d38"], str)
        iv_q = (
            "SELECT INTERVAL 1 YEAR + INTERVAL 2 MONTH + INTERVAL 3 DAY + INTERVAL 4 HOUR + INTERVAL 5 MINUTE + INTERVAL 6 SECOND + INTERVAL 789 MILLISECOND AS a, "
            "INTERVAL 0 SECOND AS z, -(INTERVAL 1 DAY + INTERVAL 2 HOUR) AS neg, NULL::INTERVAL AS nl"
        )
        iv_cols, iv_rows = su.fetch_arrow_page(con, iv_q)
        assert iv_cols == ["a", "z", "neg", "nl"]
        assert json.loads(resp_cls(content=None).render(iv_rows)) == [
            {"a": "1 year 2 months 3 days 04:05:06.789", "z": "00:00:00", "neg": "-1 day -02:00:00", "nl": None}
        ]
        assert su.project_select_sql(con, "it") == 'SELECT "id", "d0", "d2" FROM "it"'
        with patch.object(su, "describe_cols", return_value=[]), pytest.raises(ValueError, match="no columns"):
            su.project_select_sql(con, "it")
        con.execute("CREATE TABLE clusters_v2 (id INT); CREATE TABLE clusters_v10 (id INT)")
        assert su.resolve_active_clusters_table(con) == "clusters_v10"
        assert su.apply_deterministic_seed(con, 42) == 42
    finally:
        con.close()
    assert su.resolve_resources_dir().name == "resources"
    assert len(su.build_uk_rap_provenance({"seed": 42})["settings_hash16"]) == 16
    assert su.split_top_level_or_rules("((l.a = r.a) OR (l.b = r.b OR (l.c = r.c)))") == [
        "l.a = r.a",
        "l.b = r.b",
        "l.c = r.c",
    ]
    assert su.split_top_level_or_rules("(l.a = r.a AND (l.b = r.b OR l.c = r.c))") == [
        "(l.a = r.a AND (l.b = r.b OR l.c = r.c))"
    ]


@pytest.mark.parametrize(
    ("tot_gb", "av_gb", "exp"),
    [
        (128.0, 96.0, int(0.45 * 96 * 1024**3)),
        (16.0, 8.0, int(0.45 * 8 * 1024**3)),
        (4.0, 500 / 1024, 256 * 1024**2),
        (1.2, 0.8, 256 * 1024**2),
    ],
)
def test_memory_governor_limits_low_memory_and_temp_spill(
    tot_gb: float, av_gb: float, exp: int, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify MemoryGovernor DuckDB memory clamping, low-memory threshold, thread scaling, and temp spill routing."""
    gov = MemoryGovernor()
    with patch.object(gov, "get_memory_info", return_value=MemoryInfo(int(tot_gb * 1024**3), int(av_gb * 1024**3))):
        val = gov.calculate_duckdb_memory_limit()
        assert val == exp
        assert val >= MIN_DUCKDB_MEMORY_BYTES

    mem = gov.get_memory_info()
    assert 0 < mem.available_bytes <= mem.total_bytes
    assert gov.calibrate_hardware(sample_pairs=1_000).pairs_per_sec >= 5_000.0
    with patch.object(gov, "get_memory_info", return_value=MemoryInfo(8 * 1024**3, LOW_MEMORY_THRESHOLD_BYTES - 1)):
        assert gov.is_low_memory() is True
        assert gov.calculate_threads() == 1
    with patch.object(gov, "get_memory_info", return_value=MemoryInfo(16 * 1024**3, 4 * 1024**3)):
        assert gov.is_low_memory() is False
        exp_threads = min(max(1, os.cpu_count() or 1), max(1, gov.calculate_duckdb_memory_limit() // (384 << 20)))
        assert gov.calculate_threads() == exp_threads
    with patch("os.cpu_count", return_value=16):
        assert MemoryGovernor(override_mem_limit=768 << 20).calculate_threads() == 2
        assert MemoryGovernor(override_mem_limit=767 << 20).calculate_threads() == 1
        assert MemoryGovernor(override_mem_limit=16 << 30).calculate_threads() == 16
        assert MemoryGovernor(override_mem_limit=256 << 20, override_threads=6).calculate_threads() == 6
    with patch("os.cpu_count", return_value=3):
        assert MemoryGovernor(override_mem_limit=16 << 30).calculate_threads() == 3

    tp = tmp_path / "temp"
    fb = Path(tempfile.gettempdir()) / "fused_temp"
    with patch.object(gov, "get_disk_free_bytes", side_effect=lambda p: 80 * 1024**3 if str(fb) in str(p) else 1024**3):
        assert gov.resolve_temp_directory(tp, 5 * 1024**3)[0] == fb

    con = temp_project_store.get_duckdb_connection()
    temp_project_store.apply_governor_limits(con)
    cfg = dict(
        con.execute(
            "SELECT name, value FROM duckdb_settings() "
            "WHERE name IN ('max_memory','threads','preserve_insertion_order','enable_external_file_cache')"
        ).fetchall()
    )
    assert cfg["preserve_insertion_order"] == "false"
    assert cfg["enable_external_file_cache"] == "false"
    assert "max_memory" in cfg
    assert gov.format_bytes_for_duckdb(256 << 20) == "256MiB"
    assert gov.format_bytes_for_duckdb(1023 << 20) == "1023MiB"
    assert gov.format_bytes_for_duckdb(1024 << 20) == "1.00GiB"


@pytest.mark.asyncio
async def test_sidecar_handshake_signals_and_faulthandler(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SidecarServer.startup FUSED_READY handshake, capture_signals, and _enable_native_faulthandler."""
    monkeypatch.setattr(main_mod, "_FAULT_LOG_HANDLE", None)
    monkeypatch.setenv("FUSE_LOG_DIR", str(tmp_path / "flogs"))
    enabled_calls: list[dict[str, object]] = []
    try:
        with patch.object(faulthandler, "enable", side_effect=lambda **kw: enabled_calls.append(kw)):
            main_mod._enable_native_faulthandler()
            main_mod._enable_native_faulthandler()
            assert len(enabled_calls) == 1
            assert enabled_calls[0].get("all_threads") is True
            assert (tmp_path / "flogs" / "native_crash.log").exists()
    finally:
        if (hdl := main_mod._FAULT_LOG_HANDLE) is not None:
            hdl.close()
        monkeypatch.setattr(main_mod, "_FAULT_LOG_HANDLE", None)

    enabled_calls.clear()
    with (
        patch.object(main_mod, "resolve_logs_dir", side_effect=OSError("ro")),
        patch.object(faulthandler, "enable", side_effect=lambda **kw: enabled_calls.append(kw)),
    ):
        main_mod._enable_native_faulthandler()
        assert enabled_calls == [{"all_threads": True}]

    srv = SidecarServer(uvicorn.Config(create_app(defer_warmup=True), host="127.0.0.1", port=0, log_config=None))
    mock_sock = MagicMock()
    mock_sock.getsockname.return_value = ("127.0.0.1", 54321)

    async def _ok_startup(_self: uvicorn.Server, sockets: object = None) -> None:
        del sockets
        srv.started = True
        srv.servers = [SimpleNamespace(sockets=[mock_sock])]  # type: ignore[list-item]

    with patch.object(uvicorn.Server, "startup", autospec=True, side_effect=_ok_startup):
        await srv.startup()
    assert srv.bound_port == 54321
    ready_line = capsys.readouterr().out.strip()
    assert ready_line.startswith("FUSED_READY ")
    assert json.loads(ready_line.removeprefix("FUSED_READY "))["port"] == 54321

    async def _empty_startup(_self: uvicorn.Server, sockets: object = None) -> None:
        del sockets
        srv.started = True
        srv.servers = []

    with (
        patch.object(uvicorn.Server, "startup", autospec=True, side_effect=_empty_startup),
        pytest.raises(RuntimeError, match="bound port"),
    ):
        await srv.startup()

    orig_sigint = signal.getsignal(signal.SIGINT)
    with srv.capture_signals():
        assert signal.getsignal(signal.SIGINT) == srv.handle_exit
    assert signal.getsignal(signal.SIGINT) == orig_sigint

    worker_calls: list[object] = []
    with patch.object(signal, "signal", side_effect=lambda *a: worker_calls.append(a)):
        worker = threading.Thread(target=lambda: srv.capture_signals().__enter__())
        worker.start()
        worker.join(timeout=2.0)
    assert worker_calls == []


def test_premount_projects_and_warmup_import_error_gate(tmp_path: Path) -> None:
    """Verify pre-mount GET /api/v1/projects store overrides and warmup_error -> 500 WARMUP_FAILED."""
    auth_hdrs = {"Authorization": f"Bearer {os.environ['FUSED_TOKEN']}"}
    pre_app = create_app(defer_warmup=True)
    fake_store = SimpleNamespace(project_dir=tmp_path / "proj", read_config=lambda: {"name": "Override Proj"})
    pre_app.dependency_overrides[get_optional_store] = lambda: fake_store
    proj_resp = TestClient(pre_app, base_url="http://127.0.0.1", headers=auth_hdrs).get("/api/v1/projects")
    assert proj_resp.status_code == 200
    assert proj_resp.json()[0]["name"] == "Override Proj"

    null_app = create_app(defer_warmup=True)
    null_app.dependency_overrides[get_optional_store] = lambda: SimpleNamespace(
        project_dir=tmp_path / "null_proj", read_config=lambda: {"name": None}
    )
    null_resp = TestClient(null_app, base_url="http://127.0.0.1", headers=auth_hdrs).get("/api/v1/projects")
    assert null_resp.status_code == 200
    assert null_resp.json()[0]["name"] == "Active Project"

    fail_app = create_app(defer_warmup=True)
    with (
        patch.object(app_mod, "_warmup_heavy_imports", side_effect=ImportError("broken igraph")),
        TestClient(fail_app, base_url="http://127.0.0.1", headers=auth_hdrs) as test_client,
    ):
        assert test_client.get("/health").status_code == 200
        err_resp = test_client.get("/api/v1/sources")
        assert err_resp.status_code == 500
        assert err_resp.json()["code"] == "WARMUP_FAILED"
        proj_err = test_client.get("/api/v1/projects")
        assert proj_err.status_code == 500
        assert proj_err.json()["code"] == "WARMUP_FAILED"
        assert isinstance(fail_app.state.warmup_error, ImportError)
        assert fail_app.state.warmup_complete.is_set() is True


def test_main_exit_codes_and_lifespan_active_store_teardown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fused_engine.__main__.main exit codes (including missing FUSED_TOKEN -> 2) and lifespan active-store close."""
    monkeypatch.setenv("FUSE_LOG_DIR", str(tmp_path / "main_logs"))
    outcomes: list[tuple[BaseException | None, int]] = [
        (None, 0),
        (KeyboardInterrupt(), 0),
        (SystemExit(None), 0),
        (SystemExit(0), 0),
        (SystemExit(2), 2),
        (SystemExit("fatal startup error"), 1),
    ]
    try:
        with patch.object(main_mod, "_enable_native_faulthandler"), patch.object(main_mod, "_check_vc_redistributable"):
            for exc, expected_rc in outcomes:
                with patch.object(SidecarServer, "run", side_effect=exc if exc is not None else lambda: None):
                    assert main_mod.main(["--port", "0", "--log-level", "error"]) == expected_rc
            with monkeypatch.context() as mp:
                mp.delenv("FUSED_TOKEN", raising=False)
                assert main_mod.main(["--port", "0", "--log-level", "error"]) == 2
                mp.setenv("FUSED_TOKEN", "   ")
                assert main_mod.main(["--port", "0", "--log-level", "error"]) == 2
    finally:
        flog.configure_logging(log_path=None, log_level="info")

    ls_store = ProjectStore(tmp_path / "ls_proj")
    ls_store.initialize_layout("Lifespan Teardown")
    _ = ls_store.get_duckdb_connection()
    set_active_store(ls_store)
    try:
        eager_app = create_app(defer_warmup=False)
        eager_ev = eager_app.state.warmup_complete
        with (
            patch.object(app_mod, "_warmup_heavy_imports") as warmup_spy,
            TestClient(eager_app, base_url="http://127.0.0.1") as test_client,
        ):
            assert test_client.get("/health").status_code == 200
            assert eager_app.state.warmup_complete is eager_ev
            assert eager_ev.is_set() is True
            assert get_optional_store() is ls_store
        warmup_spy.assert_not_called()
        assert get_optional_store() is None
        assert ls_store.is_closed is True
    finally:
        ls_store.close()
        set_active_store(None)


def test_scrub_pii_paths_and_tokens_prefix_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify scrub_pii_paths_and_tokens enforces trailing delimiters on home dirs and USERNAME/USER."""
    monkeypatch.setenv("USERPROFILE", r"C:\Users\al")
    monkeypatch.setenv("HOME", "/home/al")
    monkeypatch.setenv("USERNAME", "al")
    monkeypatch.setenv("USER", "al")

    assert flog.scrub_pii_paths_and_tokens(r"C:\Users\alice\s.csv") == r"C:\Users\alice\s.csv"
    assert flog.scrub_pii_paths_and_tokens("/home/alice/s.csv") == "/home/alice/s.csv"
    assert flog.scrub_pii_paths_and_tokens(r"C:\Users\al: denied") == "<REDACTED_USER_HOME>: denied"
    assert (
        flog.scrub_pii_paths_and_tokens(r"Users\al: denied, Users\al, ok")
        == r"Users\<REDACTED_USER>: denied, Users\<REDACTED_USER>, ok"
    )
    assert flog.scrub_pii_paths_and_tokens(r"Users\alice: denied") == r"Users\alice: denied"
    hits_before = flog._compiled_env_scrubbers.cache_info().hits
    with patch.object(Path, "home", side_effect=AssertionError("Path.home() must not be called per log line")):
        assert flog.scrub_pii_paths_and_tokens(r"C:\Users\al: second") == "<REDACTED_USER_HOME>: second"
    assert flog._compiled_env_scrubbers.cache_info().hits > hits_before


def test_custom_orjson_default_drops_pydantic_v1_dict_fallback() -> None:
    """Verify custom_orjson_default serializes supported types and does not call legacy .dict() methods."""

    class _LegacyDictOnly:
        __slots__ = ()

        def dict(self) -> dict[str, int]:
            raise AssertionError("legacy .dict() fallback must not be invoked")

    with pytest.raises(TypeError, match="not JSON serializable"):
        api_responses.custom_orjson_default(_LegacyDictOnly())
    assert api_responses.custom_orjson_default(b"hi") == "hi"
    assert sorted(api_responses.custom_orjson_default({"a", "b"})) == ["a", "b"]


def test_check_vc_redistributable_win32_and_non_win32(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify _check_vc_redistributable is a no-op off win32 and warns only for missing DLLs on win32."""
    monkeypatch.setattr(sys, "platform", "linux")
    main_mod._check_vc_redistributable()
    assert capsys.readouterr().err == ""

    loaded: list[str] = []

    def _fake_windll(dll: str) -> object:
        loaded.append(dll)
        if dll == "msvcp140.dll":
            raise OSError("missing dll")
        return object()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", _fake_windll, raising=False)
    main_mod._check_vc_redistributable()
    assert loaded == ["vcruntime140.dll", "msvcp140.dll"]
    err = capsys.readouterr().err
    assert "WARNING: Missing msvcp140.dll" in err
    assert "vcruntime140.dll" not in err


def test_f058_f113_lifespan_permanent_job_shutdown_and_closed_store_409(tmp_path: Path) -> None:
    """Verify F-113 (lifespan shuts down job_manager permanently until next startup reset) and F-058 (ProjectStoreClosedError -> 409)."""
    from fused_engine.errors import FuseProblemError
    from fused_engine.jobs.manager import job_manager
    from fused_engine.storage.store import ProjectStoreClosedError

    app = create_app(defer_warmup=False)

    @app.get("/closed-store-probe")
    async def _closed_probe() -> None:
        raise ProjectStoreClosedError("ProjectStore is closed")

    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        r_409 = client.get("/closed-store-probe")
        assert r_409.status_code == 409
        assert r_409.json()["code"] == "PROJECT_CLOSED"

    with ProjectStore.open_project(tmp_path / "f113_post_life") as st:
        with pytest.raises(FuseProblemError) as post_exc:
            job_manager.submit_job(st, "predict", {}, lambda _c: None, job_id="j_after_lifespan")
        assert post_exc.value.code == "JOB_WORKER_SHUTTING_DOWN"

        with TestClient(create_app(defer_warmup=False), base_url="http://127.0.0.1"):
            jid = job_manager.submit_job(st, "predict", {}, lambda _c: None, job_id="j_restarted_lifespan")
            assert job_manager.wait_for_job_idle(jid, timeout=5.0)
        job_manager.reset()


def _restore_root_logger(orig_handlers: list[logging.Handler], orig_level: int) -> None:
    root = logging.getLogger()
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler) and h not in orig_handlers:
            h.close()
    root.handlers[:] = orig_handlers
    root.setLevel(orig_level)


def test_logging_runtime_defaults_and_resolve_logs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify deferred TYPE_CHECKING symbols stay unloaded, rotating defaults, delay=True, and resolve_logs_dir fallbacks."""
    assert "ASGIApp" not in vars(flog)
    assert "Callable" not in vars(flog)

    root = logging.getLogger()
    orig_handlers, orig_level = list(root.handlers), root.level
    delayed_log = tmp_path / "defaults.log"
    try:
        flog.configure_logging(log_path=delayed_log)
        fhs = [h for h in root.handlers if isinstance(h, RotatingFileHandler)]
        assert len(fhs) == 1
        assert fhs[0].maxBytes == 50 * 1024 * 1024
        assert fhs[0].backupCount == 5
        assert fhs[0].stream is None
        assert not delayed_log.exists()
    finally:
        _restore_root_logger(orig_handlers, orig_level)

    monkeypatch.delenv("FUSE_LOG_DIR", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setattr(flog, "_DEFAULT_HOME", str(tmp_path / "defhome"))
    assert flog.resolve_logs_dir() == tmp_path / "appdata" / "FUSE" / "logs"

    monkeypatch.delenv("APPDATA", raising=False)
    assert flog.resolve_logs_dir() == tmp_path / "defhome" / "FUSE" / "logs"

    monkeypatch.setattr(flog, "_DEFAULT_HOME", "")
    with patch.object(Path, "home", return_value=tmp_path / "pyhome"):
        assert flog.resolve_logs_dir() == tmp_path / "pyhome" / "FUSE" / "logs"


def test_logging_utc_context_and_formatter_branches() -> None:
    """Verify millisecond UTC Z formatting, bind_context_vars job_id handling, and formatter fallback/extra branches."""
    rec_ts = logging.LogRecord("fused.t", logging.INFO, __file__, 1, "hi", (), None)
    rec_ts.created = 1700000000.123456
    flog.clear_context_vars()
    assert flog.JobContextFilter().filter(rec_ts) is True
    assert rec_ts.__dict__["utc_timestamp"] == "2023-11-14T22:13:20.123Z"
    assert rec_ts.__dict__["job_id"] == "-"
    assert flog._format_utc_z(None).endswith("Z")

    flog.bind_context_vars(job_id=42)
    assert flog.get_context_vars()["job_id"] == "42"
    flog.bind_context_vars(job_id=None)
    assert flog.get_context_vars()["job_id"] is None

    flog.bind_context_vars(**{"job_" + "id": "j-dyn", "a": 1, "z": 2})
    rec_ctx = logging.LogRecord("fused.t", logging.INFO, __file__, 2, "msg", (), None)
    rec_ctx.structured_data = {"m": 3}
    assert flog.JobContextFilter().filter(rec_ctx) is True
    assert rec_ctx.__dict__["job_id"] == "j-dyn"

    rec_fallback = logging.LogRecord("fused.t", logging.INFO, __file__, 3, "msg", (), None)
    rec_fallback.structured_data = {"m": 3}
    j_fb = json.loads(flog.JSONLogFormatter().format(rec_fallback))
    c_fb = flog.ConsoleStderrFormatter().format(rec_fallback)
    assert (j_fb["job_id"], j_fb["a"], j_fb["z"], j_fb["m"]) == ("j-dyn", 1, 2, 3)
    assert "[job_id=j-dyn]" in c_fb
    assert "a=1" in c_fb
    assert "m=3" in c_fb
    assert "z=2" in c_fb
    assert "job_id=" not in c_fb.split(": msg", 1)[1]

    flog.clear_context_vars()
    rec_pre = logging.LogRecord("fused.t", logging.INFO, __file__, 4, "msg", (), None)
    rec_pre.context_vars = {"job_id": "j-rec", "a": 1, "z": 2}
    rec_pre.utc_timestamp = "2026-01-01T00:00:00.000Z"
    rec_pre.structured_data = "not-a-dict"
    j_pre = json.loads(flog.JSONLogFormatter().format(rec_pre))
    c_pre = flog.ConsoleStderrFormatter().format(rec_pre)
    assert (j_pre["timestamp"], j_pre["job_id"], j_pre["a"], j_pre["z"]) == ("2026-01-01T00:00:00.000Z", "j-rec", 1, 2)
    assert c_pre.startswith("2026-01-01T00:00:00.000Z [info] [job_id=j-rec]")

    rec_plain = logging.LogRecord("fused.t", logging.INFO, __file__, 5, "plain", (), None)
    rec_plain.context_vars = {"job_id": "j1"}
    assert not flog.ConsoleStderrFormatter().format(rec_plain).endswith(" ")


def test_dynamic_stderr_handler_and_level_parsing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify _DynamicStderrHandler edge streams, attached filter propagation, and log level parsing."""
    root = logging.getLogger()
    orig_handlers, orig_level = list(root.handlers), root.level

    class _NoClosedAttrStream:
        def __init__(self) -> None:
            self.buf: list[str] = []

        def write(self, data: str) -> int:
            self.buf.append(data)
            return len(data)

        def flush(self) -> None:
            return None

    try:
        dyn = flog._DynamicStderrHandler()
        dyn.setFormatter(flog.ConsoleStderrFormatter())
        rec = logging.LogRecord("fused.t", logging.INFO, __file__, 1, "hello", (), None)
        ws = _NoClosedAttrStream()
        monkeypatch.setattr(sys, "stderr", ws)
        dyn.emit(rec)
        assert any("hello" in chunk for chunk in ws.buf)

        closed_io = io.StringIO()
        closed_io.close()
        monkeypatch.setattr(sys, "stderr", closed_io)
        dyn.emit(rec)
        monkeypatch.setattr(sys, "stderr", None)
        dyn.emit(rec)
        monkeypatch.undo()

        flog.configure_logging(log_path=None, log_level="warning")
        assert root.level == logging.WARNING
        flog.bind_context_vars(job_id="j-flt")
        logging.getLogger("fused.flt").warning("flt-msg")
        assert "[job_id=j-flt]" in capsys.readouterr().err

        flog.configure_logging(log_path=None, log_level="info")
        assert root.level == logging.INFO
        flog.configure_logging(log_path=None, log_level="TRACE")
        assert root.level == 5
    finally:
        _restore_root_logger(orig_handlers, orig_level)


def test_configure_logging_file_handler_lifecycle_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify FileHandler closing on reconfigure, empty-str subclass fallback, relative path parent check, and OSError."""
    root = logging.getLogger()
    orig_handlers, orig_level = list(root.handlers), root.level
    try:
        open_log = tmp_path / "open.log"
        flog.configure_logging(log_path=open_log)
        fh = next(h for h in root.handlers if isinstance(h, RotatingFileHandler))
        logging.getLogger("fused.open").info("open-stream")
        assert fh.stream is not None
        spy_non_file = logging.NullHandler()
        spy_close = MagicMock()
        spy_non_file.close = spy_close  # type: ignore[method-assign]
        root.addHandler(spy_non_file)
        flog.configure_logging(log_path=None)
        assert fh.stream is None
        spy_close.assert_not_called()

        class _EmptySubStr(str):
            pass

        monkeypatch.setenv("FUSE_LOG_DIR", str(tmp_path / "default_dir"))
        flog.configure_logging(log_path=_EmptySubStr(""))
        fh_def = next(h for h in root.handlers if isinstance(h, RotatingFileHandler))
        assert Path(fh_def.baseFilename) == (tmp_path / "default_dir" / "fused_engine.log").resolve()

        monkeypatch.chdir(tmp_path)
        with patch.object(Path, "mkdir") as mkdir_spy:
            flog.configure_logging(log_path="local_rel.log")
            mkdir_spy.assert_not_called()

        flog.configure_logging(log_path=tmp_path / "d1" / "d2" / "app.log")
        assert (tmp_path / "d1" / "d2").is_dir()
        assert any(isinstance(h, RotatingFileHandler) for h in root.handlers)

        blocker = tmp_path / "blocker"
        blocker.write_text("x", encoding="utf-8")
        flog.configure_logging(log_path=blocker / "child.log")
        assert "Warning: Failed to configure file logging" in capsys.readouterr().err
    finally:
        _restore_root_logger(orig_handlers, orig_level)


@pytest.mark.asyncio
async def test_log_context_middleware_headers_and_message_types() -> None:
    """Verify LogContextMiddleware header matching, response header replacement, non-start pass-through, and scope filtering."""
    seen: list[dict[str, object]] = []
    sent: list[Message] = []

    async def _inner(scope: Scope, receive: object, send: object) -> None:
        del receive
        seen.append(flog.get_context_vars())
        if scope["type"] == "http":
            await send(
                {
                    "type": "http.response." + "start",
                    "status": 200,
                    "headers": [(b"a-hdr", b"x-request-id"), (b"X-Request-Id", b"stale"), (b"z-hdr", b"2")],
                }
            )  # type: ignore[operator]
            await send({"type": "http.response.body", "body": b"ok"})  # type: ignore[operator]
        elif scope["type"] == "websocket":
            await send({"type": "websocket.send", "text": "hi"})  # type: ignore[operator]

    async def _recv() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _snd(msg: Message) -> None:
        sent.append(msg)

    mw = flog.LogContextMiddleware(app=_inner)
    await mw({"type": "http", "headers": [(b"z-other", b"wrong"), (b"x-request-id", b"r-99")]}, _recv, _snd)
    assert seen[0] == {"request_id": "r-99"}
    assert sent[0]["headers"] == [(b"a-hdr", b"x-request-id"), (b"z-hdr", b"2"), (b"x-request-id", b"r-99")]
    assert "headers" not in sent[1]

    await mw({"type": "websocket", "headers": []}, _recv, _snd)
    assert "headers" not in sent[2]

    await mw({"type": "lifespan"}, _recv, _snd)
    assert seen[2] == {}


def test_env_scrubber_length_sorting_and_cache_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _compiled_env_scrubbers LRU maxsize, >3 home threshold, >=2 user threshold, and longest-first ordering."""
    assert flog._compiled_env_scrubbers.cache_info().maxsize == 8
    monkeypatch.setattr(flog, "_DEFAULT_HOME", "")
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.delenv("USERNAME", raising=False)
    monkeypatch.delenv("USER", raising=False)
    flog._compiled_env_scrubbers.cache_clear()

    monkeypatch.setenv("USERPROFILE", "/a")
    assert flog.scrub_pii_paths_and_tokens("/a/x") == "/a/x"
    monkeypatch.setenv("USERPROFILE", "/ab")
    assert flog.scrub_pii_paths_and_tokens("/ab/x") == "/ab/x"
    monkeypatch.setenv("USERPROFILE", "/abc")
    assert flog.scrub_pii_paths_and_tokens("/abc/x") == "<REDACTED_USER_HOME>/x"

    monkeypatch.setenv("USERPROFILE", r"C:\Users\alice")
    monkeypatch.setenv("HOME", r"C:\Users\alice\sub")
    assert flog.scrub_pii_paths_and_tokens(r"C:\Users\alice\sub\f.txt") == r"<REDACTED_USER_HOME>\f.txt"

    monkeypatch.setenv("USERNAME", "a")
    monkeypatch.setenv("USER", "a")
    assert flog.scrub_pii_paths_and_tokens(r"Users\a\f.txt") == r"Users\a\f.txt"

    monkeypatch.setenv("USERNAME", "al")
    monkeypatch.setenv("USER", r"al\sub")
    assert flog.scrub_pii_paths_and_tokens(r"Users\al\sub\f.txt") == r"Users\<REDACTED_USER>\f.txt"


def test_job_file_log_context_filtering_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify job_file_log_context guard cases, strict job_id filtering, and handler removal."""
    root = logging.getLogger()
    orig_handlers, orig_level = list(root.handlers), root.level
    try:
        root.setLevel(logging.INFO)
        with flog.job_file_log_context(None, "j1") as lf_none:
            assert lf_none is None
        with flog.job_file_log_context(Path(":memory:"), "j1") as lf_mem:
            assert lf_mem is None
        with flog.job_file_log_context(tmp_path, "") as lf_empty:
            assert lf_empty is None

        monkeypatch.chdir(tmp_path)
        with flog.job_file_log_context(Path("z_logs"), "j-rel") as lf_rel:
            assert lf_rel is not None
            assert lf_rel.exists()

        nested_dir = tmp_path / "n1" / "n2"
        target_jid = "job-" + "mid"
        before_count = len(root.handlers)
        with flog.job_file_log_context(nested_dir, target_jid) as lf_target:
            assert lf_target is not None
            fh = next(h for h in root.handlers if isinstance(h, logging.FileHandler) and h not in orig_handlers)
            flog.clear_context_vars()
            logging.getLogger("fused.jctx").info("skip-unbound")
            flog.bind_context_vars(job_id="job-aaa")
            logging.getLogger("fused.jctx").info("skip-low")
            flog.bind_context_vars(job_id="job-zzz")
            logging.getLogger("fused.jctx").info("skip-high")

            r_rec = logging.LogRecord("fused.jctx", logging.INFO, __file__, 1, "ok", (), None)
            r_rec.job_id = target_jid
            flog.clear_context_vars()
            assert fh.filters[-1](r_rec) is True  # type: ignore[operator]
            r_rec.job_id = "other"
            flog.bind_context_vars(job_id=target_jid)
            assert fh.filters[-1](r_rec) is True  # type: ignore[operator]
            flog.bind_context_vars(job_id="other")
            assert fh.filters[-1](r_rec) is False  # type: ignore[operator]

            flog.bind_context_vars(job_id=target_jid)
            logging.getLogger("fused.jctx").info("keep-target")
        assert len(root.handlers) == before_count
        log_txt = lf_target.read_text(encoding="utf-8")
        assert "keep-target" in log_txt
        assert all(s not in log_txt for s in ("skip-unbound", "skip-low", "skip-high"))
    finally:
        _restore_root_logger(orig_handlers, orig_level)


def test_job_file_log_context_pruning(tmp_path: Path) -> None:
    """Verify job_file_log_context retains 50 logs by default and prunes oldest mtime logs with missing_ok=True."""
    root = logging.getLogger()
    orig_handlers, orig_level = list(root.handlers), root.level
    try:
        prune_dir = tmp_path / "prune_default"
        prune_dir.mkdir()
        for i in range(51):
            p = prune_dir / f"job-old-{i:02d}.log"
            p.write_text("x", encoding="utf-8")
            os.utime(p, (1000.0 + i, 1000.0 + i))
        with flog.job_file_log_context(prune_dir, "new1"):
            pass
        assert len(list(prune_dir.glob("job-*.log"))) == 50

        order_dir = tmp_path / "prune_order"
        order_dir.mkdir()
        for idx_f, ts in ((1, 1000.0), (2, 2000.0), (3, 3000.0)):
            fp = order_dir / f"job-old-{idx_f}.log"
            fp.write_text("x", encoding="utf-8")
            os.utime(fp, (ts, ts))
        seen_missing_ok: list[object] = []
        orig_unlink = Path.unlink

        def _spy_unlink(self: Path, missing_ok: bool = False) -> None:
            seen_missing_ok.append(missing_ok)
            orig_unlink(self, missing_ok=missing_ok)

        with patch.object(Path, "unlink", _spy_unlink), flog.job_file_log_context(order_dir, "4", max_retained=2):
            pass
        assert seen_missing_ok == [True, True]
        assert not (order_dir / "job-old-1.log").exists()
        assert not (order_dir / "job-old-2.log").exists()
        assert (order_dir / "job-old-3.log").exists()
        assert (order_dir / "job-4.log").exists()
    finally:
        _restore_root_logger(orig_handlers, orig_level)


def test_sql_scanner_helper_boundary_invariants() -> None:
    """Verify internal SQL scanner helper invariants unreachable from public redact_sql_literals."""
    assert flog._match_dollar_tag("", 0) is None
    assert flog._match_dollar_tag("a", 0) is None
    assert flog._match_dollar_tag("$a", 2) is None
    assert flog._is_opening_pos_on_line("'a", 0) is True
    assert flog._is_opening_pos_on_line("E'a", 1) is True
    assert flog._is_opening_pos_on_line("a'a", 1) is False
    assert flog._is_e_prefix_before("e'", 0) is False
    assert flog._is_e_prefix_before("e'", 1) is True
    assert flog._is_e_prefix_before("ae'", 2) is False

    st = flog._SqlScanState()
    assert st.ensure_dollar_index("$$x$$")["$$"] == [0, 3]
    assert flog._scan_single_quote("'a'", 0, allow_backslash=False, state=st) == 3

    st_eq = flog._SqlScanState()
    st_eq.unclosed_sq_from = 1
    assert flog._scan_single_quote("x'a\nb'c", 1, allow_backslash=False, state=st_eq) == 3

    st_d1 = flog._SqlScanState()
    assert flog._scan_dollar_quote("$$a$$ $$b$$", 0, 2, st_d1) == 5
    assert st_d1.dollar_cursors["$$"] == 2

    st_d2 = flog._SqlScanState()
    assert flog._scan_dollar_quote("$$a\nb$$ $$c$$", 0, 2, st_d2) == 7
    assert st_d2.dollar_cursors["$$"] == 2


def test_sql_scanner_low_level_edge_boundaries() -> None:
    """Verify low-level _line_end_from, tag, quote, E-prefix, and quoted-ident boundary invariants."""
    assert flog._line_end_from("a\r", 0) == 1
    assert flog._line_end_from("a\n\r", 0) == 1
    assert flog._line_end_from("\n\r", 0) == 0
    assert flog._line_end_from("a\r\n", 0) == 1
    assert flog._match_dollar_tag("$", 5) is None
    assert flog._match_dollar_tag("!", 0) is None
    assert flog._read_word_lower("a", 5) == ""
    assert flog._is_opening_pos_on_line("Ea", 1) is False
    assert flog._is_opening_pos_on_line("aE'x", 2) is False
    assert flog._is_e_prefix_before("  ae'x", 4) is False
    assert flog._is_e_prefix_before("'e", 0) is False
    assert flog._is_e_prefix_before("e'a", 1) is True

    st = flog._SqlScanState()
    assert st.ensure_dollar_index("$$x$$") == {"$$": [0, 3], "$x$": [1]}
    assert flog._scan_single_quote("'a'", quote_pos=0, allow_backslash=False, state=st) == 3
    with pytest.raises(TypeError):
        flog._scan_single_quote("'a'", 0, False, st)  # type: ignore[call-arg]

    st_eq = flog._SqlScanState()
    st_eq.unclosed_sq_from = 1
    assert flog._scan_single_quote("x'a'c", 1, allow_backslash=False, state=st_eq) == 5

    st_lt = flog._SqlScanState()
    st_lt.unclosed_sq_from = 3
    assert flog._scan_single_quote("x'a' 'b'", 1, allow_backslash=False, state=st_lt) == 4

    st_big = flog._SqlScanState()
    st_big.unclosed_sq_from = 300
    assert flog._scan_single_quote(("x" * 300) + "'a'c", 300, allow_backslash=False, state=st_big) == 304

    st_nl = flog._SqlScanState()
    st_nl.unclosed_sq_from = 1
    assert flog._scan_single_quote("x'\na'", 1, allow_backslash=False, state=st_nl) == 2

    assert flog._scan_quoted_ident('"a""', 0) == 4
    assert flog._scan_quoted_ident('"abc""d"', 0) == 8


def test_logging_non_interned_job_id_closed_stream_and_kw_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify non-interned job_id matching, closed stderr guard, and keyword-only max_retained."""

    class _ClosedTrapStream:
        closed = True

        def write(self, _data: str) -> int:
            raise AssertionError("must not write to closed stream")

        def flush(self) -> None:
            return None

    pfx = "job_"
    non_intern_key = f"{pfx}id"
    rec = logging.LogRecord("fused.t", logging.INFO, __file__, 1, "msg", (), None)
    rec.structured_data = {non_intern_key: "j-non", "x": 1}
    flog.clear_context_vars()
    formatted = flog.ConsoleStderrFormatter().format(rec)
    assert "[job_id=j-non]" in formatted
    assert "x=1" in formatted
    assert "job_id=" not in formatted.split(": msg", 1)[1]

    dyn = flog._DynamicStderrHandler()
    dyn.setFormatter(flog.ConsoleStderrFormatter())
    monkeypatch.setattr(sys, "stderr", _ClosedTrapStream())
    dyn.emit(rec)
    monkeypatch.undo()

    with flog.job_file_log_context(logs_dir=None, job_id="j1") as lf_kw:
        assert lf_kw is None
    with pytest.raises(TypeError):
        flog.job_file_log_context(None, "j1", 5)  # type: ignore[call-arg]

    root = logging.getLogger()
    orig_handlers, orig_level = list(root.handlers), root.level
    target_jid = "".join(["job-", "mid"])
    non_intern_jid = "".join(["job", "-mid"])
    assert target_jid == non_intern_jid
    assert target_jid is not non_intern_jid
    try:
        with flog.job_file_log_context(tmp_path / "jlogs", target_jid) as lf:
            assert lf is not None
            fh = next(h for h in root.handlers if isinstance(h, logging.FileHandler) and h not in orig_handlers)
            flt: Any = fh.filters[-1]
            r_rec = logging.LogRecord("fused.t", logging.INFO, __file__, 2, "ok", (), None)
            r_rec.job_id = non_intern_jid
            flog.clear_context_vars()
            assert flt(r_rec) is True
            r_rec.job_id = "other"
            flog.bind_context_vars(job_id=non_intern_jid)
            assert flt(r_rec) is True
    finally:
        _restore_root_logger(orig_handlers, orig_level)


def test_app_warmup_lifecycle_and_cors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify deferred warmup mounting, idempotent router mount, task cancel on shutdown, and dev CORS origins."""
    monkeypatch.setenv("FUSED_FRONTEND_PORT", "5173")
    origins_ok = app_mod._allowed_cors_origins(dev_mode=True)
    assert "http://localhost:5173" in origins_ok
    assert "http://127.0.0.1:5173" in origins_ok

    monkeypatch.setenv("FUSED_FRONTEND_PORT", "99999")
    origins_bad = app_mod._allowed_cors_origins(dev_mode=True)
    assert all("99999" not in o for o in origins_bad)

    auth_hdrs = {"Authorization": f"Bearer {os.environ['FUSED_TOKEN']}"}
    warm_app = create_app(defer_warmup=True)
    with TestClient(warm_app, base_url="http://127.0.0.1", headers=auth_hdrs) as client:
        resp = client.get("/api/v1/comparisons/palette")
        assert resp.status_code == 200
        assert warm_app.state.routers_mounted is True
        app_mod._mount_all_routers(warm_app)
        assert warm_app.state.routers_mounted is True

    entered = threading.Event()
    release = threading.Event()

    def _blocking_warmup() -> None:
        entered.set()
        release.wait(timeout=5.0)

    cancel_app = create_app(defer_warmup=True)
    try:
        with (
            patch.object(app_mod, "_warmup_heavy_imports", side_effect=_blocking_warmup),
            TestClient(cancel_app, base_url="http://127.0.0.1"),
        ):
            assert entered.wait(timeout=5.0)
    finally:
        release.set()


def test_app_host_guard_premount_auth_and_error_mapping() -> None:
    """Verify host header allowlist, premount projects auth failure, and disk-full/reader/unhandled error mapping."""
    import errno
    import sqlite3

    auth_hdrs = {"Authorization": f"Bearer {os.environ['FUSED_TOKEN']}"}
    pre_app = create_app(defer_warmup=True)
    unauth = TestClient(pre_app, base_url="http://127.0.0.1").get("/api/v1/projects")
    assert unauth.status_code == 401

    err_app = create_app(defer_warmup=False)

    class IngestReaderError(Exception):
        pass

    @err_app.get("/err-enospc")
    async def _err_enospc() -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    @err_app.get("/err-sqlite-full")
    async def _err_sqlite_full() -> None:
        exc = sqlite3.OperationalError("disk full")
        exc.sqlite_errorname = "SQLITE_FULL"
        raise exc

    @err_app.get("/err-ingest")
    async def _err_ingest() -> None:
        raise IngestReaderError("bad csv encoding")

    @err_app.get("/err-unhandled")
    async def _err_unhandled() -> None:
        raise RuntimeError("unexpected boom")

    with TestClient(err_app, base_url="http://127.0.0.1", headers=auth_hdrs, raise_server_exceptions=False) as client:
        r_host_bracket = client.get("/health", headers={"Host": "[::1"})
        assert r_host_bracket.status_code == 400
        assert r_host_bracket.json()["code"] == "INVALID_HOST_HEADER"
        assert app_mod._is_allowed_loopback_host(["127.0.0.1", "localhost"]) is False

        r_disk = client.get("/err-enospc")
        assert r_disk.status_code == 507
        assert r_disk.json()["code"] == "DISK_FULL"

        r_sq = client.get("/err-sqlite-full")
        assert r_sq.status_code == 507
        assert r_sq.json()["code"] == "DISK_FULL"

        r_ing = client.get("/err-ingest")
        assert r_ing.status_code == 400
        assert r_ing.json()["code"] == "INGEST_READER_ERROR"

        r_500 = client.get("/err-unhandled")
        assert r_500.status_code == 500
        assert r_500.json()["code"] == "FUSE_INTERNAL_ERROR"


@pytest.mark.parametrize(
    ("dev_mode", "origin", "expect_allowed"),
    [
        ("1", "http://127.0.0.1:5173", True),
        ("1", "http://tauri.localhost", True),
        ("0", "http://tauri.localhost", True),
        ("1", "https://evil.example", False),
        ("0", "http://127.0.0.1:5173", False),
    ],
)
def test_cors_headers_preserved_on_mapped_and_unhandled_exceptions(
    monkeypatch: pytest.MonkeyPatch, dev_mode: str, origin: str, expect_allowed: bool
) -> None:
    """Verify mapped (409) and unhandled (500) exceptions pass through CORSMiddleware with strict origin checks."""
    from fused_engine.storage.store import ProjectStoreClosedError

    monkeypatch.setenv("FUSE_DEV_MODE", dev_mode)
    app = create_app(defer_warmup=False)

    @app.get("/_cors/closed")
    async def _closed() -> None:
        raise ProjectStoreClosedError("ProjectStore is closed")

    @app.get("/_cors/boom")
    async def _boom() -> None:
        raise RuntimeError("unhandled boom")

    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        r_409 = client.get("/_cors/closed", headers={"Origin": origin})
        r_500 = client.get("/_cors/boom", headers={"Origin": origin})

    assert r_409.status_code == 409
    assert r_409.json()["code"] == "PROJECT_CLOSED"
    assert r_500.status_code == 500
    assert r_500.json()["code"] == "FUSE_INTERNAL_ERROR"
    expected = origin if expect_allowed else None
    assert r_409.headers.get("access-control-allow-origin") == expected
    assert r_500.headers.get("access-control-allow-origin") == expected


def test_w1b_security_headers_and_explicit_cors_allowlists(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify security headers (preserving S-03 review iframe) and explicit CORS method/header allowlists."""
    from fastapi.middleware.cors import CORSMiddleware

    monkeypatch.setenv("FUSED_TOKEN", "w1b-sec-token")
    app = create_app(defer_warmup=False)
    cors_mw: Any = next(m for m in app.user_middleware if getattr(m, "cls", None) is CORSMiddleware)
    assert cors_mw.kwargs["allow_methods"] != ["*"]
    assert cors_mw.kwargs["allow_headers"] != ["*"]
    assert set(cors_mw.kwargs["allow_methods"]) == {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}
    assert {str(h).lower() for h in cors_mw.kwargs["allow_headers"]} == {
        "authorization",
        "content-type",
        "accept",
        "x-request-id",
        "last-event-id",
        "cache-control",
    }

    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as client:
        r_ok = client.get("/health")
        assert r_ok.headers.get("x-content-type-options") == "nosniff"
        assert r_ok.headers.get("referrer-policy") == "no-referrer"

        r_host = client.get("/health", headers={"Host": "evil.example"})
        assert r_host.status_code == 400
        assert r_host.headers.get("x-content-type-options") == "nosniff"
        assert r_host.headers.get("referrer-policy") == "no-referrer"

        r_tool = client.get("/api/v1/review/tool/invalid-ticket")
        assert r_tool.headers.get("x-content-type-options") == "nosniff"
        assert r_tool.headers.get("referrer-policy") == "no-referrer"
        assert "x-frame-options" not in r_tool.headers
        assert "content-security-policy" not in r_tool.headers

        r_pre_ok = client.options(
            "/api/v1/jobs/events",
            headers={
                "Origin": "tauri://localhost",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Authorization, Last-Event-ID, Cache-Control, X-Request-Id",
            },
        )
        assert r_pre_ok.status_code == 200
        assert r_pre_ok.headers.get("access-control-allow-origin") == "tauri://localhost"

        r_pre_bad_method = client.options(
            "/api/v1/health", headers={"Origin": "tauri://localhost", "Access-Control-Request-Method": "TRACE"}
        )
        assert r_pre_bad_method.status_code == 400

        r_pre_bad_hdr = client.options(
            "/api/v1/health",
            headers={
                "Origin": "tauri://localhost",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "X-Evil-Header",
            },
        )
        assert r_pre_bad_hdr.status_code == 400


def test_w1b_lifespan_waits_for_worker_unwind_before_store_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify lifespan shutdown waits for an active running job worker to unwind BEFORE store.close()."""
    from fused_engine.jobs.manager import job_manager

    events: list[str] = []
    started = threading.Event()
    st = ProjectStore.open_project(tmp_path / "lifespan_unwind_proj")
    orig_close = st.close

    def _tracked_close() -> None:
        events.append("store_close")
        orig_close()

    monkeypatch.setattr(st, "close", _tracked_close)
    set_active_store(st)
    try:
        with TestClient(create_app(defer_warmup=False), base_url="http://127.0.0.1"):

            def _cancellable_runner(ctx: Any) -> None:
                started.set()
                ctx.cancel_flag.wait(timeout=5.0)
                time.sleep(0.05)
                events.append("worker_unwound")

            job_manager.submit_job(st, "predict", {}, _cancellable_runner, job_id="j_unwind_order")
            assert started.wait(timeout=5.0)
    finally:
        job_manager.reset()
        set_active_store(None)
        if not st.is_closed:
            orig_close()
    assert events == ["worker_unwound", "store_close"]


def _named_exc(name: str, bases: tuple[type[BaseException], ...] = (Exception,)) -> Any:
    return type(name, bases, {})


def _fake_request(path: str, headers: list[tuple[bytes, bytes]], app_obj: Any = None) -> Any:
    from starlette.requests import Request

    scope: Any = {"type": "http", "method": "GET", "path": path, "headers": headers}
    if app_obj is not None:
        scope["app"] = app_obj
    return Request(scope)


def _body(resp: Any) -> dict[str, Any]:
    return dict(json.loads(bytes(resp.body).decode("utf-8")))


def test_app_exception_map_exact_tuples_subclass_and_precedence() -> None:
    """Pin every _EXCEPTION_MAP entry, MRO subclass lookup, ingest fallback, and disk-full precedence."""
    from fused_engine.storage.locking import ProjectLockError

    expected: dict[str, tuple[int, str, str, str]] = {
        "ReadOnlySQLViolationError": (
            403,
            "Read-Only SQL Violation",
            "SQL_READ_ONLY_VIOLATION",
            "Only read-only SELECT expressions and approved macros are permitted.",
        ),
        "ProjectLockError": (
            409,
            "Project Locked",
            "PROJECT_LOCKED",
            "Close any other FUSE window or process using this project directory.",
        ),
        "ProjectStoreClosedError": (
            409,
            "Project Closed",
            "PROJECT_CLOSED",
            "Reopen the project and retry the operation.",
        ),
        "UnsupportedFormatError": (
            400,
            "Unsupported File Format",
            "UNSUPPORTED_FORMAT",
            "Provide .csv, .tsv, .parquet, .jsonl, .ndjson, or .xlsx.",
        ),
        "LegacyExcelFormatError": (
            422,
            "Legacy Excel Format",
            "LEGACY_EXCEL_FORMAT",
            "Convert legacy binary .xls files to .xlsx or CSV.",
        ),
        "EmptyFileError": (
            422,
            "Empty File",
            "EMPTY_FILE",
            "Provide a non-empty data file containing at least one header or row.",
        ),
        "SheetNotFoundError": (
            422,
            "Sheet Not Found",
            "SHEET_NOT_FOUND",
            "Verify that the requested sheet name exists in the workbook.",
        ),
        "CorruptedFileError": (
            422,
            "Corrupted File",
            "CORRUPTED_FILE",
            "Verify the file is not corrupted, truncated, or password-protected.",
        ),
        "ValidationError": (
            422,
            "Validation Error",
            "FUSE_VALIDATION_ERROR",
            "Fix the invalid fields in the request payload or configuration.",
        ),
        "IntegrityError": (
            409,
            "Database Constraint Conflict",
            "INTEGRITY_CONFLICT",
            "Verify referenced identifiers exist and unique constraints hold.",
        ),
    }
    assert expected == app_mod._EXCEPTION_MAP
    for name, tup in expected.items():
        cls = _named_exc(name)
        assert app_mod._map_unhandled_exception(cls("exact detail")) == tup
        sub = _named_exc("Sub" + name, (cls,))
        assert app_mod._map_unhandled_exception(sub("sub detail")) == tup
    assert (
        app_mod._map_unhandled_exception(su.ReadOnlySQLViolationError("bad sql"))
        == expected["ReadOnlySQLViolationError"]
    )
    assert app_mod._map_unhandled_exception(ProjectLockError("locked")) == expected["ProjectLockError"]
    assert app_mod._map_unhandled_exception(sqlite3.IntegrityError("fk")) == expected["IntegrityError"]
    disk = (507, "Insufficient Storage", "DISK_FULL", "Free disk space on the project or temporary drive and retry.")
    val_cls = _named_exc("ValidationError")
    assert app_mod._map_unhandled_exception(val_cls("database or disk is full")) == disk
    ingest_cls = _named_exc("IngestReaderError")
    ingest = (400, "Ingestion Reader Error", "INGEST_READER_ERROR", "Verify file format, permissions, and encoding.")
    assert app_mod._map_unhandled_exception(ingest_cls("bad csv")) == ingest
    assert app_mod._map_unhandled_exception(_named_exc("SubIngest", (ingest_cls,))("bad")) == ingest
    both = _named_exc("BothKinds", (ingest_cls, val_cls))
    assert app_mod._map_unhandled_exception(both("both")) == expected["ValidationError"]
    assert app_mod._map_unhandled_exception(RuntimeError("plain")) is None
    assert app_mod._map_unhandled_exception(ValueError("database or disk is full")) == disk


def test_app_disk_full_detection_matrix() -> None:
    """Cover ENOSPC/orig/sqlite_errorname/sqlite_errorcode/text branches with both-sides-independent cases."""

    class _Wrapped(Exception):
        pass

    def _wrapped(orig: Any, msg: str = "boom") -> _Wrapped:
        exc = _Wrapped(msg)
        exc.orig = orig  # type: ignore[attr-defined]
        return exc

    assert app_mod._is_disk_full_error(OSError(errno.ENOSPC, "No space left")) is True
    assert app_mod._is_disk_full_error(OSError(errno.EACCES, "denied")) is False
    fake_errno = RuntimeError("x")
    fake_errno.errno = errno.ENOSPC  # type: ignore[attr-defined]
    assert app_mod._is_disk_full_error(fake_errno) is False
    assert app_mod._is_disk_full_error(_wrapped(OSError(errno.ENOSPC, "space"))) is True
    assert app_mod._is_disk_full_error(_wrapped(OSError(errno.EIO, "io"))) is False
    assert app_mod._is_disk_full_error(_wrapped(fake_errno)) is False
    named = RuntimeError("boom")
    named.sqlite_errorname = "SQLITE_FULL"  # type: ignore[attr-defined]
    assert app_mod._is_disk_full_error(named) is True
    assert app_mod._is_disk_full_error(_wrapped(named)) is True
    coded = RuntimeError("boom")
    coded.sqlite_errorcode = sqlite3.SQLITE_FULL  # type: ignore[attr-defined]
    coded.sqlite_errorname = "SQLITE_CONSTRAINT"  # type: ignore[attr-defined]
    assert app_mod._is_disk_full_error(coded) is True
    assert app_mod._is_disk_full_error(_wrapped(coded)) is True
    other_code = RuntimeError("boom")
    other_code.sqlite_errorcode = sqlite3.SQLITE_CONSTRAINT  # type: ignore[attr-defined]
    other_code.sqlite_errorname = "SQLITE_CONSTRAINT"  # type: ignore[attr-defined]
    assert app_mod._is_disk_full_error(other_code) is False
    str_code = RuntimeError("boom")
    str_code.sqlite_errorcode = str(sqlite3.SQLITE_FULL)  # type: ignore[attr-defined]
    assert app_mod._is_disk_full_error(str_code) is False
    assert app_mod._is_disk_full_error(RuntimeError("DATABASE OR DISK IS FULL")) is True
    assert app_mod._is_disk_full_error(RuntimeError("prefix database or disk is full suffix")) is True
    assert app_mod._is_disk_full_error(RuntimeError("failed: SQLITE_FULL")) is True
    assert app_mod._is_disk_full_error(RuntimeError("x sqlite_full y")) is True
    assert app_mod._is_disk_full_error(RuntimeError("disk almost full")) is False
    assert app_mod._is_disk_full_error(RuntimeError("sqlite ful")) is False
    assert app_mod._is_disk_full_error(RuntimeError("ordinary")) is False


def test_app_port_suffix_and_loopback_host_boundaries() -> None:
    """Pin port 0/1/65535/65536, bare colon, non-ASCII digits, whitespace/comma, and bracketed hosts."""
    port_cases: list[tuple[str, bool]] = [
        ("", True),
        (":", False),
        (":0", False),
        (":1", True),
        (":80", True),
        (":00080", True),
        (":65535", True),
        (":65536", False),
        (":99999", False),
        (": 80", False),
        (":80 ", False),
        (":-1", False),
        (":+80", False),
        (":80x", False),
        ("80", False),
        ("::80", False),
        (":\u0661\u0662", False),
        (":\uff11\uff12", False),
    ]
    for rest, exp in port_cases:
        assert app_mod._valid_port_suffix(rest) is exp, rest
    host_cases: list[tuple[list[str], bool]] = [
        ([], False),
        (["127.0.0.1", "localhost"], False),
        (["127.0.0.1", "localhost", "x"], False),
        ([""], False),
        ([" "], False),
        (["127.0.0.1 "], False),
        (["127.0.0.1\t"], False),
        (["127 .0.0.1"], False),
        (["127.0.0.1,localhost"], False),
        (["127.0.0.1:80,90"], False),
        (["127.0.0.1"], True),
        (["127.0.0.1:1"], True),
        (["127.0.0.1:65535"], True),
        (["127.0.0.1:0"], False),
        (["127.0.0.1:65536"], False),
        (["LOCALHOST"], True),
        (["LocalHost:8080"], True),
        (["localhost:"], False),
        (["localhost:80:90"], False),
        (["1ocalhost"], False),
        (["[::1]"], True),
        (["[::1]:1"], True),
        (["[::1]:65535"], True),
        (["[::1]:0"], False),
        (["[::1]:65536"], False),
        (["[::1]:"], False),
        (["[::1"], False),
        (["[::1]extra"], False),
        (["[::2]"], False),
        (["::1"], False),
        (["evil.com"], False),
        (["evil.com:80"], False),
    ]
    for hosts, exp in host_cases:
        assert app_mod._is_allowed_loopback_host(hosts) is exp, hosts


def test_app_cors_origins_env_port_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin dev/non-dev origin lists and FUSED_FRONTEND_PORT boundaries/strip/non-ASCII handling."""
    tauri = ["tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"]
    dev = ["http://localhost:1420", "http://127.0.0.1:1420", "http://localhost:5173", "http://127.0.0.1:5173"]
    monkeypatch.setenv("FUSED_FRONTEND_PORT", "5173")
    assert app_mod._allowed_cors_origins(dev_mode=False) == tauri
    for raw, extra in [
        ("0", []),
        ("1", ["http://localhost:1", "http://127.0.0.1:1"]),
        ("65535", ["http://localhost:65535", "http://127.0.0.1:65535"]),
        ("65536", []),
        (" 5173 ", ["http://localhost:5173", "http://127.0.0.1:5173"]),
        ("  ", []),
        ("", []),
        ("abc", []),
        ("-1", []),
        ("+80", []),
        ("\uff15\uff11\uff17\uff13", []),
        ("080", ["http://localhost:080", "http://127.0.0.1:080"]),
    ]:
        monkeypatch.setenv("FUSED_FRONTEND_PORT", raw)
        assert app_mod._allowed_cors_origins(dev_mode=True) == [*tauri, *dev, *extra], raw


def test_app_problem_response_context_header_and_null_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin request_id ctx-over-header fallback, job_id stringification, context, and headers."""
    from fused_engine.errors import FuseProblemError

    req = _fake_request("/probe", [(b"x-request-id", b"hdr-9")])
    err = FuseProblemError(
        418,
        "teapot detail",
        title="Teapot",
        code="TEAPOT",
        remediation="Brew.",
        problem_type="https://x/teapot",
        context={"a": 1},
        headers={"X-One": "1"},
    )
    monkeypatch.setattr(app_mod, "get_context_vars", lambda: {"request_id": "ctx-9", "job_id": "job-7"})
    resp = app_mod._problem_response(req, err)
    assert resp.status_code == 418
    assert resp.headers["x-one"] == "1"
    assert resp.headers["content-type"].startswith("application/problem+json")
    assert _body(resp) == {
        "type": "https://x/teapot",
        "title": "Teapot",
        "status": 418,
        "detail": "teapot detail",
        "instance": "/probe",
        "remediation": "Brew.",
        "code": "TEAPOT",
        "request_id": "ctx-9",
        "job_id": "job-7",
        "context": {"a": 1},
    }
    monkeypatch.setattr(app_mod, "get_context_vars", lambda: {"request_id": "", "job_id": None})
    assert _body(app_mod._problem_response(req, err))["request_id"] == "hdr-9"
    assert _body(app_mod._problem_response(req, err))["job_id"] is None
    monkeypatch.setattr(app_mod, "get_context_vars", lambda: {"request_id": "0", "job_id": "0"})
    zero_body: dict[str, Any] = _body(app_mod._problem_response(req, err))
    assert (zero_body["request_id"], zero_body["job_id"]) == ("0", "0")
    monkeypatch.setattr(app_mod, "get_context_vars", dict)
    bare_req = _fake_request("/bare", [])
    bare_body: dict[str, Any] = _body(app_mod._problem_response(bare_req, FuseProblemError(400, "bad")))
    assert bare_body["request_id"] is None
    assert bare_body["job_id"] is None
    assert bare_body["context"] == {}
    assert bare_body["title"] == "Bad Request"
    assert bare_body["code"] == "FUSE_BAD_REQUEST"
    assert bare_body["type"] == "https://fuse.local/problems/fuse-bad-request"
    empty_hdr = app_mod._problem_response(bare_req, FuseProblemError(400, "bad", headers={}))
    assert "x-one" not in empty_hdr.headers


def test_app_http_problem_response_non_str_title_and_headers() -> None:
    """Pin non-string detail stringification, preserved title, about:blank type, and header propagation."""
    from starlette.exceptions import HTTPException as StarletteHTTPException

    from fused_engine.errors import FuseProblemError

    req = _fake_request("/http-probe", [(b"x-request-id", b"hdr-http")])
    fuse_err = FuseProblemError(
        409, "mine", title="Mine", code="MINE", remediation="Fix.", problem_type="https://x/mine", context={"k": 2}
    )
    fuse_body: dict[str, Any] = _body(app_mod._http_problem_response(req, fuse_err))
    assert fuse_body["title"] == "Mine"
    assert fuse_body["type"] == "https://x/mine"
    assert fuse_body["context"] == {"k": 2}
    dict_resp = app_mod._http_problem_response(req, StarletteHTTPException(404, detail={"field": "x"}))  # type: ignore[arg-type]
    dict_body: dict[str, Any] = _body(dict_resp)
    assert dict_resp.status_code == 404
    assert dict_body["detail"] == "{'field': 'x'}"
    assert dict_body["title"] == "Not Found"
    assert dict_body["type"] == "about:blank"
    assert dict_body["code"] == "FUSE_NOT_FOUND"
    list_body: dict[str, Any] = _body(
        app_mod._http_problem_response(req, StarletteHTTPException(400, detail=["a"]))  # type: ignore[arg-type]
    )
    assert list_body["detail"] == "['a']"
    assert list_body["title"] == "Bad Request"
    titled = StarletteHTTPException(400, "plain detail")
    titled.title = "Custom Title"  # type: ignore[attr-defined]
    titled_body: dict[str, Any] = _body(app_mod._http_problem_response(req, titled))
    assert titled_body["title"] == "Custom Title"
    assert titled_body["detail"] == "plain detail"
    assert titled_body["code"] == "FUSE_BAD_REQUEST"
    hdr_resp = app_mod._http_problem_response(
        req,
        StarletteHTTPException(403, detail=123, headers={"X-H": "v"}),  # type: ignore[arg-type]
    )
    hdr_body: dict[str, Any] = _body(hdr_resp)
    assert hdr_resp.headers["x-h"] == "v"
    assert hdr_body["detail"] == "123"
    assert hdr_body["title"] == "Forbidden"
    assert hdr_body["type"] == "about:blank"


def _handler_probe_app(monkeypatch: pytest.MonkeyPatch) -> Any:
    from fastapi.exceptions import RequestValidationError
    from starlette.exceptions import HTTPException as StarletteHTTPException

    from fused_engine.errors import FuseProblemError
    from fused_engine.storage.locking import ProjectLockError

    class ValidationError(Exception):
        pass

    monkeypatch.setenv("FUSED_TOKEN", "handler-token")
    app = create_app(defer_warmup=False)
    assert StarletteHTTPException in app.exception_handlers
    assert RequestValidationError in app.exception_handlers
    assert Exception in app.exception_handlers

    @app.get("/t-readonly")
    async def _t_readonly() -> None:
        raise su.ReadOnlySQLViolationError("DROP TABLE x")

    @app.get("/t-lock")
    async def _t_lock() -> None:
        raise ProjectLockError("locked exact")

    @app.get("/t-validation")
    async def _t_validation() -> None:
        raise ValidationError("payload invalid")

    @app.get("/t-integrity")
    async def _t_integrity() -> None:
        raise sqlite3.IntegrityError("fk exact")

    @app.get("/t-http")
    async def _t_http() -> None:
        raise StarletteHTTPException(418, "short and stout", headers={"X-Tea": "green"})

    @app.get("/t-problem")
    async def _t_problem() -> None:
        raise FuseProblemError(
            409,
            "mine detail",
            title="Mine Title",
            code="MINE",
            remediation="Fix mine.",
            problem_type="https://x/mine",
            context={"k": 2},
            headers={"X-Mine": "1"},
        )

    @app.get("/t-two")
    async def _t_two(a: int, b: int) -> dict[str, int]:
        return {"a": a, "b": b}

    return app


def test_app_exception_handlers_exact_via_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin exact mapped/http/problem bodies via TestClient."""
    app = _handler_probe_app(monkeypatch)
    hdrs = {"Authorization": "Bearer handler-token", "x-request-id": "req-handler"}
    with TestClient(app, base_url="http://127.0.0.1", headers=hdrs, raise_server_exceptions=False) as client:
        r = client.get("/t-readonly")
        assert r.status_code == 403
        assert r.json()["title"] == "Read-Only SQL Violation"
        assert r.json()["code"] == "SQL_READ_ONLY_VIOLATION"
        assert r.json()["remediation"] == "Only read-only SELECT expressions and approved macros are permitted."
        assert r.json()["type"] == "about:blank"
        assert r.json()["detail"] == "DROP TABLE x"
        assert r.json()["request_id"] == "req-handler"
        r = client.get("/t-lock")
        assert r.status_code == 409
        assert r.json()["title"] == "Project Locked"
        assert r.json()["code"] == "PROJECT_LOCKED"
        assert r.json()["remediation"] == "Close any other FUSE window or process using this project directory."
        assert r.json()["detail"] == "locked exact"
        r = client.get("/t-validation")
        assert r.status_code == 422
        assert r.json()["title"] == "Validation Error"
        assert r.json()["code"] == "FUSE_VALIDATION_ERROR"
        assert r.json()["remediation"] == "Fix the invalid fields in the request payload or configuration."
        r = client.get("/t-integrity")
        assert r.status_code == 409
        assert r.json()["title"] == "Database Constraint Conflict"
        assert r.json()["code"] == "INTEGRITY_CONFLICT"
        assert r.json()["remediation"] == "Verify referenced identifiers exist and unique constraints hold."
        r = client.get("/t-http")
        assert r.status_code == 418
        assert r.json()["title"] == "I'm a Teapot"
        assert r.json()["type"] == "about:blank"
        assert r.json()["code"] == "FUSE_ERROR"
        assert r.json()["remediation"] == "Check parameters and retry."
        assert r.headers["x-tea"] == "green"
        r = client.get("/t-problem")
        assert r.status_code == 409
        assert r.json()["context"] == {"k": 2}
        assert r.json()["type"] == "https://x/mine"
        assert r.headers["x-mine"] == "1"


def test_app_validation_handler_error_counts_via_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin RequestValidationError context counts and unmatched-route 404 body."""
    app = _handler_probe_app(monkeypatch)
    hdrs = {"Authorization": "Bearer handler-token", "x-request-id": "req-handler"}
    with TestClient(app, base_url="http://127.0.0.1", headers=hdrs, raise_server_exceptions=False) as client:
        r = client.get("/t-two")
        assert r.status_code == 422
        assert r.json()["title"] == "Unprocessable Entity"
        assert r.json()["type"] == "about:blank"
        assert r.json()["context"] == {"errors": 2}
        assert r.json()["code"] == "FUSE_VALIDATION_ERROR"
        assert "missing" in r.json()["detail"]
        r = client.get("/t-two", params={"a": 1})
        assert r.json()["context"] == {"errors": 1}
        r = client.get("/definitely-missing")
        assert r.status_code == 404
        assert r.json()["title"] == "Not Found"
        assert r.json()["code"] == "FUSE_NOT_FOUND"
        assert r.json()["type"] == "about:blank"


def test_app_premount_direct_store_variants(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Pin premount []/populated id-name-path and name fallback for empty/missing/zero names."""
    monkeypatch.setenv("FUSED_TOKEN", "premount-token")
    auth = [(b"authorization", b"Bearer premount-token")]

    def _premount_with(store: Any) -> Any:
        fake_app = SimpleNamespace(dependency_overrides={get_optional_store: lambda: store})
        return app_mod._premount_projects_response(_fake_request("/api/v1/projects", auth, fake_app))

    empty_resp = _premount_with(None)
    assert empty_resp.status_code == 200
    assert json.loads(bytes(empty_resp.body).decode()) == []
    proj_dir = tmp_path / "projx"
    named = _premount_with(SimpleNamespace(project_dir=proj_dir, read_config=lambda: {"name": "ProjX"}))
    assert json.loads(bytes(named.body).decode()) == [
        {"id": str(proj_dir), "name": "ProjX", "path": str(proj_dir), "created_at": None}
    ]
    for cfg in ({"name": None}, {"name": ""}, {"name": 0}, {}):
        resp = _premount_with(SimpleNamespace(project_dir=proj_dir, read_config=lambda c=cfg: c))
        body: list[dict[str, Any]] = json.loads(bytes(resp.body).decode())
        assert body[0]["name"] == "Active Project"
        assert body[0]["id"] == str(proj_dir)
    unauth = app_mod._premount_projects_response(
        _fake_request("/api/v1/projects", [], SimpleNamespace(dependency_overrides={get_optional_store: lambda: None}))
    )
    assert unauth.status_code == 401
    assert _body(unauth)["code"] == "FUSE_UNAUTHORIZED"
    assert _body(unauth)["title"] == "Unauthorized"
    assert _body(unauth)["type"] == "about:blank"


def test_app_warmup_gate_light_paths_and_premount_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin rstrip/is_proj/light-shell, warmup-error body, trailing slash, and mounted fall-through."""
    monkeypatch.setenv("FUSED_TOKEN", "gate-token")
    auth = {"Authorization": "Bearer gate-token", "x-request-id": "req-gate"}
    app = create_app(defer_warmup=True)
    app.dependency_overrides[get_optional_store] = lambda: None
    app.state.warmup_complete.set()
    app.state.warmup_error = None
    client = TestClient(app, base_url="http://127.0.0.1", headers=auth, raise_server_exceptions=False)
    assert client.get("/api/v1/projects").json() == []
    assert client.get("/api/v1/projects/").json() == []
    assert client.get("/api/v1/projects//").json() == []
    post_resp = client.post("/api/v1/projects")
    assert post_resp.status_code == 404
    assert post_resp.json()["code"] == "FUSE_NOT_FOUND"
    app.state.warmup_error = RuntimeError("warmup exploded")
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/system/info").status_code == 200
    assert client.get("/health/").status_code == 200
    for path in ("/api/v1/sources", "/api/v1/projects"):
        r = client.get(path)
        assert r.status_code == 500, path
        assert r.json()["title"] == "Engine Warmup Failed"
        assert r.json()["code"] == "WARMUP_FAILED"
        assert (
            r.json()["remediation"] == "Inspect logs/fused_engine.log, verify bundled DuckDB extensions, and restart."
        )
        assert r.json()["type"] == "https://fuse.local/problems/warmup-failed"
        assert r.json()["detail"] == "warmup exploded"
        assert r.json()["status"] == 500
    app.state.warmup_error = None
    app.state.routers_mounted = True
    assert client.get("/api/v1/projects").status_code == 404
    assert client.get("/").status_code == 404


def test_app_create_app_dev_mode_docs_and_initial_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin FUSE_DEV_MODE docs/openapi gating, explicit overrides, and defer/mounted initial state."""
    monkeypatch.setenv("FUSE_DEV_MODE", "1")
    dev_app = create_app(defer_warmup=True, title="T", version="9.9")
    assert dev_app.docs_url == "/docs"
    assert dev_app.openapi_url == "/openapi.json"
    assert dev_app.title == "T"
    assert dev_app.version == "9.9"
    assert dev_app.state.routers_mounted is False
    assert dev_app.state.warmup_error is None
    assert dev_app.state.warmup_complete.is_set() is False
    assert dev_app.state.shutdown_event.is_set() is False
    explicit = create_app(defer_warmup=True, docs_url="/custom-docs", openapi_url="/custom.json")
    assert explicit.docs_url == "/custom-docs"
    assert explicit.openapi_url == "/custom.json"
    for val in ("0", "true", "2", "1 ", ""):
        monkeypatch.setenv("FUSE_DEV_MODE", val)
        plain = create_app(defer_warmup=True)
        assert plain.docs_url is None, val
        assert plain.openapi_url is None, val
    monkeypatch.delenv("FUSE_DEV_MODE", raising=False)
    assert create_app(defer_warmup=True).docs_url is None
    eager = create_app(defer_warmup=False)
    assert eager.state.routers_mounted is True
    assert eager.state.warmup_complete.is_set() is True


def test_app_security_headers_preserve_and_host_guard_exact() -> None:
    """Pin setdefault header preservation and exact host-guard problem body/port outcomes."""
    from starlette.responses import Response

    custom = Response(status_code=200, headers={"X-Content-Type-Options": "custom"})
    returned = app_mod._apply_security_headers(custom)
    assert returned.headers["x-content-type-options"] == "custom"
    assert returned.headers["referrer-policy"] == "no-referrer"
    fresh = app_mod._apply_security_headers(Response())
    assert fresh.headers["x-content-type-options"] == "nosniff"
    app = create_app(defer_warmup=False)
    hdrs = {"x-request-id": "req-host"}
    with TestClient(app, base_url="http://127.0.0.1", headers=hdrs, raise_server_exceptions=False) as client:
        assert client.get("/health", headers={"Host": "LOCALHOST:65535"}).status_code == 200
        assert client.get("/health", headers={"Host": "[::1]:1"}).status_code == 200
        assert client.get("/health", headers={"Host": "127.0.0.1:65536"}).status_code == 400
        assert client.get("/health", headers={"Host": "127.0.0.1:0"}).status_code == 400
        bad = client.get("/health", headers={"Host": "evil.example"})
        assert bad.status_code == 400
        assert bad.json() == {
            "type": "https://fuse.local/problems/invalid-host-header",
            "title": "Invalid Host Header",
            "status": 400,
            "detail": "Invalid or disallowed Host header.",
            "instance": "/health",
            "remediation": "Send requests strictly to loopback (127.0.0.1, localhost, or [::1]).",
            "code": "INVALID_HOST_HEADER",
            "request_id": "req-host",
            "job_id": None,
            "context": {},
        }
        assert bad.headers["x-content-type-options"] == "nosniff"


def test_app_trim_heap_and_warmup_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin gc.collect, linux malloc_trim(0), warmup import order/list, failure stop, and verify call."""
    with patch.object(gc, "collect") as collect_spy:
        monkeypatch.setattr(sys, "platform", "win32")
        app_mod._trim_process_heap()
        collect_spy.assert_called_once_with()
    monkeypatch.undo()
    fake_lib = SimpleNamespace(malloc_trim=MagicMock())
    with patch.object(gc, "collect") as collect_spy, patch.object(ctypes, "CDLL", return_value=fake_lib) as cdll_spy:
        monkeypatch.setattr(sys, "platform", "linux")
        app_mod._trim_process_heap()
        collect_spy.assert_called_once_with()
        cdll_spy.assert_called_once_with("libc.so.6")
        fake_lib.malloc_trim.assert_called_once_with(0)
        assert fake_lib.malloc_trim.argtypes == (ctypes.c_size_t,)
    with patch.object(gc, "collect"), patch.object(ctypes, "CDLL", side_effect=OSError("no libc")):
        monkeypatch.setattr(sys, "platform", "linux")
        app_mod._trim_process_heap()
    monkeypatch.undo()

    compat_mod: Any = sys.modules.get("fused_engine.splink_layer._compat") or importlib.import_module(
        "fused_engine.splink_layer._compat"
    )
    recorded: list[str] = []

    def _fake_import(name: str) -> object:
        recorded.append(name)
        return SimpleNamespace(router=object())

    with (
        patch.object(importlib, "import_module", side_effect=_fake_import),
        patch.object(compat_mod, "verify_splink_compat") as verify_spy,
    ):
        app_mod._warmup_heavy_imports()
        verify_spy.assert_called_once_with()
    routers = [
        "projects",
        "ingest",
        "profile",
        "normalize",
        "libraries",
        "blocking",
        "comparisons",
        "training",
        "predict",
        "review",
        "dashboard",
        "outputs",
        "charts",
    ]
    assert recorded == [
        "duckdb",
        "pyarrow",
        "sqlglot",
        "splink",
        "igraph",
        *[f"fused_engine.api.routers.{n}" for n in routers],
    ]
    recorded.clear()

    def _failing_import(name: str) -> object:
        recorded.append(name)
        if name == "splink":
            raise ImportError("splink broken")
        return SimpleNamespace(router=object())

    with (
        patch.object(importlib, "import_module", side_effect=_failing_import),
        patch.object(compat_mod, "verify_splink_compat") as verify_spy,
        pytest.raises(ImportError, match="splink broken"),
    ):
        app_mod._warmup_heavy_imports()
    verify_spy.assert_not_called()
    assert recorded == ["duckdb", "pyarrow", "sqlglot", "splink"]


def test_app_mount_all_routers_exact_and_idempotent() -> None:
    """Pin mounting every router once with /api/v1 prefix and early return on second call."""
    recorded: list[str] = []

    def _fake_import(name: str) -> Any:
        recorded.append(name)
        return SimpleNamespace(router=f"router:{name}")

    fake_app: Any = SimpleNamespace(
        state=SimpleNamespace(routers_mounted=False), include_router=MagicMock(), openapi_schema="stale"
    )
    with patch.object(importlib, "import_module", side_effect=_fake_import):
        app_mod._mount_all_routers(fake_app)
        assert fake_app.include_router.call_count == 13
        assert fake_app.state.routers_mounted is True
        assert fake_app.openapi_schema is None
        app_mod._mount_all_routers(fake_app)
        assert fake_app.include_router.call_count == 13
    assert len(recorded) == 13
    prefixes = [c.kwargs["prefix"] for c in fake_app.include_router.call_args_list]
    assert prefixes == ["/api/v1"] * 13


@pytest.mark.asyncio
async def test_app_shutdown_engine_resources_branches(caplog: pytest.LogCaptureFixture) -> None:
    """Pin shutdown_event, warmup cancel, invalidate suppression, 1.0s unwind wait, and not-drained warning."""
    import fused_engine.jobs.manager as jm_mod

    fake_store: Any = SimpleNamespace(close=MagicMock())
    fake_manager = SimpleNamespace(
        shutdown=MagicMock(),
        has_store_jobs=MagicMock(return_value=True),
        wait_for_store_idle=MagicMock(return_value=True),
    )
    invalidated: list[str] = []
    cleared: list[Any] = []

    async def _never() -> None:
        await asyncio.Event().wait()

    app = create_app(defer_warmup=True)
    task = asyncio.create_task(_never())
    fake_bus = SimpleNamespace(shutdown=MagicMock())
    with (
        patch.object(app_mod, "event_bus", fake_bus),
        patch.object(jm_mod, "job_manager", fake_manager),
        patch.object(app_mod, "invalidate_cache_sync", side_effect=lambda: invalidated.append("inv")),
        patch.object(app_mod, "get_optional_store", lambda: fake_store),
        patch.object(app_mod, "set_active_store", lambda v: cleared.append(v)),
        caplog.at_level(logging.WARNING, logger="fused_engine.app"),
    ):
        await app_mod._shutdown_engine_resources(app, task)
    assert task.done() is True
    assert task.cancelled() is True
    assert app.state.shutdown_event.is_set() is True
    assert fake_bus.shutdown.call_count == 1
    assert invalidated == ["inv"]
    assert cleared == [None]
    fake_manager.shutdown.assert_called_once_with(permanent=True)
    fake_manager.wait_for_store_idle.assert_called_once_with(fake_store, 1.0)
    assert fake_store.close.call_count == 1
    assert "Timed out waiting" not in caplog.text

    done_task = asyncio.create_task(asyncio.sleep(0))
    await done_task
    fake_manager.shutdown.reset_mock()
    fake_manager.has_store_jobs.reset_mock()
    fake_manager.wait_for_store_idle.reset_mock()
    fake_store.close.reset_mock()
    caplog.clear()
    with (
        patch.object(app_mod, "event_bus", SimpleNamespace(shutdown=MagicMock())),
        patch.object(jm_mod, "job_manager", fake_manager),
        patch.object(app_mod, "invalidate_cache_sync", side_effect=RuntimeError("inv fail")),
        patch.object(app_mod, "get_optional_store", lambda: fake_store),
        patch.object(app_mod, "set_active_store", lambda v: None),
        caplog.at_level(logging.WARNING, logger="fused_engine.app"),
    ):
        await app_mod._shutdown_engine_resources(app, done_task)
    fake_manager.wait_for_store_idle.assert_called_once_with(fake_store, 1.0)
    assert "Timed out waiting" not in caplog.text
    assert fake_store.close.call_count == 1

    fake_manager.wait_for_store_idle.reset_mock(return_value=True)
    fake_manager.wait_for_store_idle.side_effect = None
    fake_manager.wait_for_store_idle.return_value = False
    fake_manager.shutdown.reset_mock()
    fake_store.close.reset_mock()
    caplog.clear()
    with (
        patch.object(app_mod, "event_bus", SimpleNamespace(shutdown=MagicMock())),
        patch.object(jm_mod, "job_manager", fake_manager),
        patch.object(app_mod, "invalidate_cache_sync", lambda: None),
        patch.object(app_mod, "get_optional_store", lambda: fake_store),
        patch.object(app_mod, "set_active_store", lambda v: None),
        caplog.at_level(logging.WARNING, logger="fused_engine.app"),
    ):
        await app_mod._shutdown_engine_resources(app, None)
    assert "Timed out waiting for active store jobs to unwind before closing store" in caplog.text
    assert fake_store.close.call_count == 1


@pytest.mark.asyncio
async def test_app_shutdown_store_gating_branches() -> None:
    """Pin has_store_jobs=False gate, shutdown-failure suppression, and store-None gating."""
    import fused_engine.jobs.manager as jm_mod

    fake_store: Any = SimpleNamespace(close=MagicMock())
    fake_manager = SimpleNamespace(
        shutdown=MagicMock(),
        has_store_jobs=MagicMock(return_value=False),
        wait_for_store_idle=MagicMock(return_value=True),
    )
    app = create_app(defer_warmup=True)
    with (
        patch.object(app_mod, "event_bus", SimpleNamespace(shutdown=MagicMock())),
        patch.object(jm_mod, "job_manager", fake_manager),
        patch.object(app_mod, "invalidate_cache_sync", lambda: None),
        patch.object(app_mod, "get_optional_store", lambda: fake_store),
        patch.object(app_mod, "set_active_store", lambda v: None),
    ):
        await app_mod._shutdown_engine_resources(app, None)
    fake_manager.has_store_jobs.assert_called_once_with(fake_store)
    fake_manager.wait_for_store_idle.assert_not_called()
    assert fake_store.close.call_count == 1

    fake_manager.shutdown.reset_mock()
    fake_manager.shutdown.side_effect = RuntimeError("shutdown fail")
    fake_manager.has_store_jobs.reset_mock()
    fake_store.close.reset_mock()
    with (
        patch.object(app_mod, "event_bus", SimpleNamespace(shutdown=MagicMock())),
        patch.object(jm_mod, "job_manager", fake_manager),
        patch.object(app_mod, "invalidate_cache_sync", lambda: None),
        patch.object(app_mod, "get_optional_store", lambda: fake_store),
        patch.object(app_mod, "set_active_store", lambda v: None),
    ):
        await app_mod._shutdown_engine_resources(app, None)
    fake_manager.has_store_jobs.assert_not_called()
    assert fake_store.close.call_count == 1

    fake_manager.shutdown.reset_mock()
    fake_manager.shutdown.side_effect = None
    fake_manager.has_store_jobs.reset_mock()
    with (
        patch.object(app_mod, "event_bus", SimpleNamespace(shutdown=MagicMock())),
        patch.object(jm_mod, "job_manager", fake_manager),
        patch.object(app_mod, "invalidate_cache_sync", lambda: None),
        patch.object(app_mod, "get_optional_store", lambda: None),
        patch.object(app_mod, "set_active_store", lambda v: None),
    ):
        await app_mod._shutdown_engine_resources(app, None)
    fake_manager.has_store_jobs.assert_not_called()


@pytest.mark.asyncio
async def test_app_lifespan_reset_and_task_branches() -> None:
    """Pin lifespan job_manager.reset only when module loaded, invalidate, and warmup task pass-through."""
    import fused_engine.jobs.manager as jm_mod

    shutdown_calls: list[tuple[Any, Any]] = []

    async def _fake_shutdown(app_arg: Any, task_arg: Any) -> None:
        shutdown_calls.append((app_arg, task_arg))

    reset_spy = MagicMock()
    invalidated: list[str] = []
    mounted_app = create_app(defer_warmup=True)
    mounted_app.state.routers_mounted = True
    with (
        patch.object(jm_mod, "job_manager", SimpleNamespace(reset=reset_spy)),
        patch.object(app_mod, "invalidate_cache_sync", side_effect=lambda: invalidated.append("inv")),
        patch.object(app_mod, "_shutdown_engine_resources", _fake_shutdown),
    ):
        async with app_mod.lifespan(mounted_app):
            reset_spy.assert_called_once_with()
            assert invalidated == ["inv"]
    assert shutdown_calls == [(mounted_app, None)]

    reset_spy.reset_mock()
    invalidated.clear()
    shutdown_calls.clear()
    warm_app = create_app(defer_warmup=True)
    mount_calls: list[Any] = []
    with (
        patch.object(jm_mod, "job_manager", SimpleNamespace(reset=reset_spy)),
        patch.object(app_mod, "invalidate_cache_sync", side_effect=lambda: invalidated.append("inv")),
        patch.object(app_mod, "_shutdown_engine_resources", _fake_shutdown),
        patch.object(app_mod, "_warmup_heavy_imports", lambda: None),
        patch.object(app_mod, "_mount_all_routers", lambda a: mount_calls.append(a)),
        patch.object(app_mod, "_trim_process_heap", lambda: None),
    ):
        async with app_mod.lifespan(warm_app):
            reset_spy.assert_called_once_with()
            await warm_app.state.warmup_complete.wait()
    assert len(shutdown_calls) == 1
    passed_task = shutdown_calls[0][1]
    assert passed_task is not None
    await passed_task
    assert warm_app.state.warmup_complete.is_set() is True
    assert warm_app.state.warmup_error is None
    assert mount_calls == [warm_app]


@pytest.mark.asyncio
async def test_app_lifespan_absent_manager_module() -> None:
    """Pin lifespan/create_app skipping job_manager reset when the module is absent from sys.modules."""
    shutdown_calls: list[tuple[Any, Any]] = []

    async def _fake_shutdown(app_arg: Any, task_arg: Any) -> None:
        shutdown_calls.append((app_arg, task_arg))

    saved_mod = sys.modules.pop("fused_engine.jobs.manager", None)
    absent_app = create_app(defer_warmup=True)
    absent_app.state.routers_mounted = True
    try:
        with (
            patch.object(app_mod, "invalidate_cache_sync", lambda: None),
            patch.object(app_mod, "_shutdown_engine_resources", _fake_shutdown),
        ):
            async with app_mod.lifespan(absent_app):
                assert "fused_engine.jobs.manager" not in sys.modules
    finally:
        if saved_mod is not None:
            sys.modules["fused_engine.jobs.manager"] = saved_mod

    saved_mod2 = sys.modules.pop("fused_engine.jobs.manager", None)
    try:
        with patch.object(app_mod, "_mount_all_routers", lambda _a: None):
            eager = create_app(defer_warmup=False)
        assert "fused_engine.jobs.manager" not in sys.modules
        assert eager.state.warmup_complete.is_set() is True
        assert eager.state.routers_mounted is False
    finally:
        if saved_mod2 is not None:
            sys.modules["fused_engine.jobs.manager"] = saved_mod2
