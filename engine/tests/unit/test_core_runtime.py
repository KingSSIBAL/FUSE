"""Unit tests for core runtime: P-15 <1.8s cold-start & <=200MB RSS, S-19 UTC Z/PII logging, sqlutil guards, and MemoryGovernor."""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import io
import json
import logging
import os
import shutil
import signal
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
