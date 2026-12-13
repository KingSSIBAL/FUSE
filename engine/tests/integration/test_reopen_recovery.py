"""Consolidated Reopen, Parquet Hydration, Lockfile, Recovery, DSU & Governance Integration Tests."""

from __future__ import annotations

import concurrent.futures
import logging as stdlib_logging
import os
import socket
import sqlite3
import threading
import time
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
import sqlglot
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session
from sqlglot import exp

from fused_engine import governor as gov_mod
from fused_engine.app import create_app
from fused_engine.cluster.runner import cluster_predictions
from fused_engine.jobs.events import EventBus, event_bus
from fused_engine.jobs.manager import JobCancelledException, JobContext, JobManager, boot_recover
from fused_engine.logging import bind_context_vars, clear_context_vars, configure_logging
from fused_engine.normalize import STEP_REGISTRY, MacroCompiler, preview_macro_transformations
from fused_engine.schemas import MacroDefinition, MacroStep
from fused_engine.splink_layer._compat import verify_splink_compat
from fused_engine.storage import database as db_mod
from fused_engine.storage import models as m
from fused_engine.storage.store import ProjectLockError, ProjectStore

from .conftest import wait_for_job, wait_for_job_async

if TYPE_CHECKING:
    import duckdb
    from httpx import AsyncClient

ENGINE_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = ENGINE_DIR.parent


def test_f27_ci_local_script_exists() -> None:
    assert (REPO_ROOT / "scripts" / "ci_local.ps1").exists()


def test_f23_f26_governance_reopen_and_duckdb_invariants(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, dynamic_port: int, tmp_path: Path
) -> None:
    assert (
        ephemeral_duckdb_con.execute("SELECT path FROM duckdb_databases() WHERE database_name = 'memory'").fetchone()
        is not None
    )
    assert dynamic_port > 1024
    assert not Path("project.duckdb").exists()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", dynamic_port))
        assert sock.getsockname()[1] == dynamic_port

    # Behavioral reopen & Splink compat check (replaces hand-rolled regex source scanner)
    assert verify_splink_compat()["compatible"] is True
    proj_dir = tmp_path / "gov_reopen_proj"
    with ProjectStore.open_project(proj_dir) as s1:
        rows = s1.write_parquet_atomic(
            "SELECT 1 AS unique_id, 'Ada' AS surname", s1.sources_dir / "ada.parquet", mount_view_as="src_ada"
        )
        assert rows == 1
        assert list(proj_dir.rglob("*.duckdb*")) == []
    with ProjectStore.open_project(proj_dir) as s2:
        con2 = s2.get_duckdb_connection()
        assert con2.execute("SELECT unique_id, surname FROM src_ada").fetchone() == (1, "Ada")
        assert list(proj_dir.rglob("*.duckdb*")) == []

    stmts = sqlglot.parse("1=1; DROP TABLE IF EXISTS canary;", read="duckdb")
    assert len(stmts) > 1 or any(isinstance(s, exp.Drop) for s in stmts)
    ephemeral_duckdb_con.interrupt()
    assert ephemeral_duckdb_con.execute("SELECT isnan('NaN'::DOUBLE), isinf('Infinity'::DOUBLE)").fetchone() == (
        True,
        True,
    )


def test_reopen_parquet_hydration_lock_contention_yaml_and_spills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_dir = tmp_path / "reopen_proj"
    with ProjectStore.open_project(proj_dir) as s1:
        assert (proj_dir / ".fuse.lock").exists()
        with pytest.raises(ProjectLockError, match="already locked"):
            ProjectStore.open_project(proj_dir)
        con1 = s1.get_duckdb_connection()
        src_pq = s1.sources_dir / "people.parquet"
        norm_pq = proj_dir / "cache" / "norm_people.parquet"
        clust_pq = proj_dir / "cache" / "clusters_v1.parquet"
        scored_dir = proj_dir / "pairs" / "0123456789abcdef" / "scored" / "v1"
        norm_pq.parent.mkdir(parents=True, exist_ok=True)
        scored_dir.mkdir(parents=True, exist_ok=True)
        con1.execute(
            f"COPY (SELECT 1 AS unique_id, 'Alice' AS surname) TO '{src_pq.as_posix()}' (FORMAT PARQUET); "
            f"COPY (SELECT 1 AS unique_id, 'alice' AS surname) TO '{norm_pq.as_posix()}' (FORMAT PARQUET); "
            f"COPY (SELECT 'c1' AS cluster_id, 1 AS unique_id) TO '{clust_pq.as_posix()}' (FORMAT PARQUET); "
            f"COPY (SELECT 1 AS unique_id_l, 2 AS unique_id_r, 4.5 AS match_weight) TO '{(scored_dir / 'part_0.parquet').as_posix()}' (FORMAT PARQUET)"
        )
        s1.write_config(
            {
                **s1.read_config(),
                "name": "HydratedProj",
                "link_mode": "link_and_dedupe",
                "sources": [{"name": "people", "file_path": str(src_pq), "unique_id_col": "unique_id"}],
            }
        )
        with s1.get_sqlite_session() as sess:
            sess.add(m.AuditLog(actor="curator", action="save_cfg", target="project.yaml", details_json={"ok": True}))
            sess.commit()

    assert not (proj_dir / "project.yaml").exists()
    (proj_dir / "project.yaml").write_text("name: StaleYamlOverride\n", encoding="utf-8")
    with ProjectStore.open_project(proj_dir) as s2:
        assert s2.read_config()["name"] == "HydratedProj"
        con2 = s2.get_duckdb_connection()
        views = {r[0] for r in con2.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall()}
        assert {"norm_people", "clusters_v1"}.issubset(views)
        assert con2.execute("SELECT surname FROM norm_people").fetchone() == ("alice",)
        assert con2.execute("SELECT cluster_id FROM clusters_v1").fetchone() == ("c1",)
        with s2.get_sqlite_session() as sess:
            logs = sess.execute(select(m.AuditLog).order_by(m.AuditLog.id)).scalars().all()
            assert [r.action for r in logs] == ["project_created", "save_cfg"]
            assert logs[0].actor == "system"
        (f_free := s2.temp_dir / "s1.tmp").write_text("x", encoding="utf-8")
        (f_lock := s2.temp_dir / "s2_locked.tmp").write_text("y", encoding="utf-8")
        s2._duckdb_con = None
        orig_unlink = Path.unlink

        def _busy_unlink(self_p: Path, missing_ok: bool = False) -> None:
            if self_p == f_lock:
                raise PermissionError(13, "busy")
            orig_unlink(self_p, missing_ok=missing_ok)

        with monkeypatch.context() as mp, f_lock.open("r+"):
            if os.name != "nt":
                mp.setattr(Path, "unlink", _busy_unlink)
            s2.clean_orphan_spills()
            assert not f_free.exists()
            assert f_lock.exists()


def test_job_boot_recovery_fifo_and_cancel(temp_project_store: ProjectStore) -> None:
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(m.Job(id="crashed-99", kind="prediction", params_json={"m": "v1"}, status="running"))
        sess.commit()

    jm = JobManager()
    try:
        boot_recover(temp_project_store)
        with temp_project_store.get_sqlite_session() as sess:
            rec = sess.get(m.Job, "crashed-99")
            assert rec is not None
            assert rec.status == "interrupted"
            assert rec.finished_at is not None

        order: list[str] = []

        def _fifo_1(c: JobContext) -> None:
            order.append("1s")
            c.record_checkpoint("s1", "k1", "", 1, 1)
            order.append("1d")

        def _fifo_2(c: JobContext) -> None:
            order.append("2s")
            c.record_checkpoint("s2", "k2", "", 2, 1)
            order.append("2d")

        j1 = jm.submit_job(temp_project_store, "t", {}, _fifo_1)
        j2 = jm.submit_job(temp_project_store, "t", {}, _fifo_2)
        assert wait_for_job(temp_project_store, j2).status == "done"
        assert order == ["1s", "1d", "2s", "2d"]
        assert j1 != j2

        ev = threading.Event()

        def _cancellable(ctx: JobContext) -> None:
            ev.set()
            ctx.cancel_flag.wait(5.0)
            ctx.check_cancelled()

        jc = jm.submit_job(temp_project_store, "cancel_job", {}, _cancellable)
        assert ev.wait(timeout=5.0)
        assert jm.cancel_job(jc)
        assert wait_for_job(temp_project_store, jc).status == "cancelled"
    finally:
        jm.shutdown()

    (cf := threading.Event()).set()
    with pytest.raises(JobCancelledException, match="cancelled"):
        JobContext("x", "t", {}, ProjectStore(":memory:", in_memory=True), cf).check_cancelled()


def test_job_chunk_checkpoint_resumption(temp_project_store: ProjectStore) -> None:
    ran_chunks = list[str]()
    crash_once = [True]

    def _chunk_runner(ctx: JobContext) -> None:
        for ck in ("chunk_0", "chunk_1", "chunk_2"):
            if ctx.is_checkpoint_done("score_chunk", ck):
                continue
            if ck == "chunk_1" and crash_once[0]:
                raise RuntimeError("simulated mid-chunk crash")
            out_f = temp_project_store.temp_dir / f"{ck}.parquet"
            with ctx.get_duckdb_cursor() as cur:
                cur.execute(f"COPY (SELECT 1 AS x) TO '{out_f.as_posix()}' (FORMAT PARQUET)")
            ran_chunks.append(ck)
            ctx.record_checkpoint("score_chunk", ck, str(out_f), 1, 2)

    jm = JobManager()
    try:
        jr0 = wait_for_job(
            temp_project_store,
            jm.submit_job(temp_project_store, "score_full", {}, _chunk_runner, job_id="resume-chunks"),
        )
        assert jr0.status == "failed"
        assert ran_chunks == ["chunk_0"]
        crash_once[0] = False
        ran_chunks.clear()
        jr = wait_for_job(
            temp_project_store,
            jm.submit_job(temp_project_store, "score_full", {}, _chunk_runner, job_id="resume-chunks"),
        )
        assert jr.status == "done"
        assert ran_chunks == ["chunk_1", "chunk_2"]
    finally:
        jm.shutdown()


@pytest.mark.asyncio
async def test_prewarmup_rfc9457_and_shutdown(
    client: AsyncClient, clean_env_token: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    del clean_env_token
    r422 = await client.post("/api/v1/projects/create", json={"bad": 1})
    assert r422.status_code == 422
    assert r422.headers["content-type"].startswith("application/problem+json")
    p422 = r422.json()
    assert p422["status"] == 422
    for key in ("type", "title", "detail", "remediation"):
        assert p422.get(key)

    monkeypatch.setenv("FUSED_TOKEN", "secret-tok-1")
    isolated = create_app(defer_warmup=True)
    try:
        with TestClient(isolated, base_url="http://127.0.0.1", raise_server_exceptions=False) as pc:
            ru = pc.get("/api/v1/projects")
            assert ru.status_code == 401
            assert "remediation" in ru.json()
            assert pc.post("/api/v1/system/shutdown").status_code == 401

            rw = pc.post("/api/v1/projects/create", json={"bad": 1}, headers={"Authorization": "Bearer secret-tok-1"})
            assert rw.status_code == 422
            assert rw.headers["content-type"].startswith("application/problem+json")
            assert isolated.state.warmup_complete.is_set()
            pw = rw.json()
            assert pw["status"] == 422
            for key in ("type", "title", "detail", "remediation"):
                assert pw.get(key)

            rs = pc.post("/api/v1/system/shutdown", headers={"Authorization": "Bearer secret-tok-1"})
            assert rs.status_code == 200
            assert rs.json()["status"] == "shutting_down"
    finally:
        event_bus.reset()


def test_sqlite_wal_pragmas_constraints_and_concurrent_retry(tmp_path: Path) -> None:
    eng = db_mod.create_sqlite_engine(tmp_path / "wal.sqlite", timeout=1.0)
    db_mod.init_db(eng)
    try:
        with eng.connect() as c:
            assert str(c.exec_driver_sql("PRAGMA journal_mode;").scalar()).lower() == "wal"
            assert c.exec_driver_sql("PRAGMA synchronous;").scalar() == 2
            assert c.exec_driver_sql("PRAGMA foreign_keys;").scalar() == 1
        with Session(eng) as s:
            fk_objs = (
                m.JobCheckpoint(
                    job_id="missing",
                    step="b",
                    chunk_key="0",
                    status="done",
                    output_path="x",
                    row_count=1,
                    duration_ms=1,
                ),
                m.Label(
                    id="l",
                    label_set_id="missing",
                    uid_l="1",
                    src_l="a",
                    uid_r="2",
                    src_r="b",
                    reviewer="r",
                    queue_source="m",
                ),
            )
            for obj in fk_objs:
                s.add(obj)
                with pytest.raises(IntegrityError):
                    s.commit()
                s.rollback()
            s.add(m.Meta(id=1, schema_version="1.0.0", fused_version="0.1.0", draft_config_json={"c": 0}))
            s.commit()
            bad_rows = (
                m.Meta(id=2, schema_version="1.0.0", fused_version="0.1.0"),
                *[m.Job(id=f"j_{p}", kind="t", progress=p) for p in (-0.1, 1.1, float("nan"), float("inf"))],
            )
            for bad in bad_rows:
                s.add(bad)
                with pytest.raises(IntegrityError):
                    s.commit()
                s.rollback()

        sf = db_mod.create_session_factory(eng)

        @db_mod.retriable_uow(max_retries=15, base_delay=0.005, max_delay=0.1, jitter=True)
        def _inc() -> None:
            s = sf()
            try:
                s.execute(text("BEGIN IMMEDIATE"))
                row = s.get(m.Meta, 1)
                assert row is not None
                row.draft_config_json = {"c": row.draft_config_json.get("c", 0) + 1}
                s.commit()
            except Exception:
                s.rollback()
                raise
            finally:
                s.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda _: _inc(), range(12)))
        with Session(eng) as s:
            meta_row = s.get(m.Meta, 1)
            assert meta_row is not None
            assert meta_row.draft_config_json["c"] == 12
    finally:
        eng.dispose()


def test_sqlite_labels_current_view_and_lock_retry_rollback(
    sqlite_mem_session: Session, sqlite_mem_engine: Any
) -> None:
    now = datetime.now(UTC)
    sqlite_mem_session.add_all(
        [
            m.Meta(id=1, schema_version="1.0", draft_config_json={"name": "C"}),
            m.Job(id="j1", kind="train", status="running", progress=0.5),
            m.LabelSet(id="ls1", name="Set", kind="human"),
            m.AuditLog(actor="a", action="init", target="db", details_json={}),
        ]
    )
    sqlite_mem_session.commit()
    sqlite_mem_session.add_all(
        [
            m.JobCheckpoint(
                job_id="j1", step="c", chunk_key="1", status="done", output_path="p", row_count=5, duration_ms=1
            ),
            m.ModelVersion(version="v0001", kind="em", settings_json={}, blocking_hash="h", label_set_id="ls1"),
            m.ReviewRound(id="rr1", label_set_id="ls1", model_in_version="v0001", record_ids_json=["r1"]),
        ]
    )
    sqlite_mem_session.commit()
    sqlite_mem_session.add_all(
        [
            m.Label(
                id=f"lb{i}",
                label_set_id="ls1",
                uid_l="u1",
                src_l="a",
                uid_r="u2",
                src_r="b",
                clerical_match_score=sc,
                reviewer="r",
                queue_source="m",
                round_id="rr1",
                model_version="v0001",
                created_at=now + timedelta(seconds=i),
            )
            for i, sc in enumerate((0.2, 0.85, 0.99))
        ]
    )
    sqlite_mem_session.commit()
    assert (
        sqlite_mem_session.execute(text("SELECT clerical_match_score FROM labels_current WHERE uid_l='u1'")).scalar()
        == 0.99
    )
    plan_str = " ".join(
        str(r)
        for r in sqlite_mem_session.execute(
            text("EXPLAIN QUERY PLAN SELECT * FROM labels_current WHERE label_set_id='ls1' AND uid_l='u1'")
        ).fetchall()
    )
    assert "ix_labels_pair_created" in plan_str

    assert db_mod._is_sqlite_lock_contention(sqlite3.OperationalError("database is locked"))
    assert not db_mod._is_sqlite_lock_contention(sqlite3.OperationalError("no such table: locked_users"))
    cnt = [0, 0]

    @db_mod.retriable_uow(max_retries=3, base_delay=0.005)
    def _recover(s: Session) -> str:
        cnt[0] += 1
        if cnt[0] < 3:
            raise sqlite3.OperationalError("database is locked")
        assert len(s.new) == 0
        return "ok"

    @db_mod.retriable_uow(max_retries=3, base_delay=0.005)
    def _fail_fast() -> None:
        cnt[1] += 1
        raise OperationalError("SELECT 1", [], Exception("syntax error"))

    dirty = Session(sqlite_mem_engine)
    dirty.add(m.Job(id="dirty", kind="t"))
    assert _recover(dirty) == "ok"
    assert cnt[0] == 3
    dirty.close()
    with pytest.raises(OperationalError, match="syntax error"):
        _fail_fast()
    assert cnt[1] == 1


@pytest.mark.asyncio
async def test_governor_sse_replay_coalescing_and_s19_logging(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    gov = gov_mod.MemoryGovernor()
    t0 = time.perf_counter()
    cal = gov.calibrate_hardware(sample_pairs=10_000, force=True)
    assert (time.perf_counter() - t0) < 0.8
    assert cal.pairs_per_sec >= 5_000.0
    assert cal.calibrated_at.endswith("Z")
    assert gov.calculate_duckdb_memory_limit() >= gov_mod.MIN_DUCKDB_MEMORY_BYTES
    assert gov.get_process_rss_bytes() > 0

    hi_thr = min(max(1, os.cpu_count() or 1), max(1, int(0.45 * 64 * 1024**3) // (384 << 20)))
    cases = (
        (8 * 1024**3, 500 * 1024**2, True, 1, "MiB"),
        (4 * 1024**3, 50 * 1024**2, True, 1, "256MiB"),
        (128 * 1024**3, 64 * 1024**3, False, hi_thr, "GiB"),
    )
    for tot, av, low, thr, unit in cases:
        with patch.object(gov, "get_memory_info", return_value=gov_mod.MemoryInfo(tot, av)):
            assert (gov.is_low_memory(), gov.calculate_threads()) == (low, thr)
            assert unit in gov.format_bytes_for_duckdb(gov.calculate_duckdb_memory_limit())
    with patch("psutil.virtual_memory", side_effect=RuntimeError("fail")):
        assert gov.get_memory_info().total_bytes == 8 * 1024**3
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        assert all(0.0 <= p <= 100.0 for p in ex.map(lambda _: gov.get_cpu_percent(), range(8)))

    bus = EventBus(replay_buffer_size=256)
    for ev in ("job.queued", "job.started", "job.done"):
        bus.publish_sync(ev, {"job_id": "j1"})
    gen = bus.subscribe_events(job_id="j1", last_event_id=1)
    e2 = await anext(gen)
    e3 = await anext(gen)
    await gen.aclose()
    s2 = e2.to_sse_event()
    s3 = e3.to_sse_event()
    assert (s2.id, s2.event) == ("2", "job.started")
    assert (s3.id, s3.event) == ("3", "job.done")

    with temp_project_store.uow() as s:
        s.add(m.Job(id="fast_job", kind="train_em", status="running", progress=0.0))
    ctx = JobContext("fast_job", "train_em", {}, temp_project_store, threading.Event())
    emitted: list[float] = []
    orig = event_bus.publish_sync

    def _spy_publish(event_type: str, data: dict[str, Any]) -> Any:
        if event_type == "job.progress" and data.get("job_id") == "fast_job":
            emitted.append(float(data["progress"]))
        return orig(event_type, data)

    with patch.object(event_bus, "publish_sync", side_effect=_spy_publish):
        for i in range(1, 50):
            ctx.report_progress(i, 100)
        with temp_project_store.get_sqlite_session() as s:
            fast_job = s.get(m.Job, "fast_job")
            assert fast_job is not None
            assert len(emitted) == 1
            assert fast_job.progress == 0.0
        ctx.record_checkpoint("block_slice", "slice_1_of_2", ":memory:", 100, 15)
        with temp_project_store.get_sqlite_session() as s:
            fast_job_after = s.get(m.Job, "fast_job")
            assert fast_job_after is not None
            assert abs(fast_job_after.progress - 0.49) < 1e-6

    _verify_s19_structured_logging(tmp_path)


def _verify_s19_structured_logging(tmp_path: Path) -> None:
    root = stdlib_logging.getLogger()
    orig_handlers = root.handlers[:]
    orig_level = root.level
    root.handlers.clear()
    try:
        lp = tmp_path / "s19.log"
        configure_logging(log_path=lp)
        clear_context_vars()
        bind_context_vars(job_id="job-xyz-99")
        stdlib_logging.getLogger("fused_engine.s19").info("S-19", extra={"structured_data": {"step": "b"}})
        for h in root.handlers:
            h.flush()
        raw = lp.read_text(encoding="utf-8").strip().splitlines()[-1]
        assert '"job_id": "job-xyz-99"' in raw
        assert 'Z"' in raw
    finally:
        clear_context_vars()
        for h in root.handlers[:]:
            h.close()
        root.handlers[:] = orig_handlers
        root.setLevel(orig_level)


@pytest.mark.asyncio
async def test_reserved_sql_identifiers_initcap_and_endpoints(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE \"order\" (\"user\" VARCHAR, \"group\" VARCHAR, amount INT); INSERT INTO \"order\" VALUES ('alice','admin',100),('charlie','user',300)"
    )
    with temp_project_store.get_sqlite_session() as s:
        s.execute(text('CREATE TABLE "select" (id INT PRIMARY KEY, "where" TEXT)'))
        s.execute(text("INSERT INTO \"select\" VALUES (1,'loc_a'),(2,'loc_b')"))
        s.commit()
    assert (
        await client.post("/api/v1/grid/query", json={"table_name": "order", "sort_col": "user", "sort_dir": "desc"})
    ).json()["rows"][0]["user"] == "charlie"
    assert (
        await client.post("/api/v1/grid/query", json={"table_name": "select", "sort_col": "where", "sort_dir": "desc"})
    ).json()["rows"][0]["where"] == "loc_b"
    assert (await client.get("/api/v1/tables/order/stats")).status_code == 404
    assert (await client.get("/api/v1/tables/order")).status_code == 404
    for bad in ("order; DROP TABLE u", "group table", "select*from"):
        assert (await client.post("/api/v1/grid/query", json={"table_name": bad})).status_code == 400

    assert STEP_REGISTRY["title"]("c", {}) == "INITCAP(c)"
    assert "INITCAP" in MacroCompiler._compile_step("title", "fn")[0]
    assert con.execute("SELECT initcap('josé da silva'), initcap('москва река'), initcap(NULL)").fetchone() == (
        "José Da Silva",
        "Москва Река",
        None,
    )
    pv = preview_macro_transformations(
        macro=MacroDefinition(id="m", name="T", input_column="v", output_column="vo", steps=[MacroStep(type="title")]),
        sample_values=["new york", None, ""],
        con=con,
    )
    assert pv.output_values == ["New York", None, ""]
    assert pv.rows[0].diff_segments == []

    con.execute(
        "CREATE OR REPLACE TABLE src_fake (unique_id VARCHAR, first_name VARCHAR, cluster VARCHAR); INSERT INTO src_fake VALUES ('r1','A','c1'),('r2','B','c2'); CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('r1','r2',5.2)"
    )
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "fake", "table_name": "src_fake"}]}
    )
    assert (await client.get("/api/v1/dashboard/errors")).json()["errors"][0]["error_type"] == "false_positive"
    assert len((await client.get("/api/v1/projects/datasets")).json()) >= 5
    assert (await client.get("/api/v1/outputs/bridges")).status_code == 200
    inc_resp = await client.post("/api/v1/outputs/incremental", json={"file_path": "d/in.pq", "source_name": "inc"})
    assert inc_resp.status_code == 202
    await wait_for_job_async(temp_project_store, inc_resp.json()["job_id"])


def test_active_node_connected_components_dsu_oracle(temp_project_store: ProjectStore) -> None:
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE s_nodes AS SELECT range::BIGINT AS unique_id FROM range(1, 51); CREATE OR REPLACE TABLE s_edges (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE)"
    )
    s0 = cluster_predictions(con=con, scored_table="s_edges", output_table="c_s0", input_tables=["s_nodes"])
    assert (s0.total_records, s0.singletons, s0.multi_record_clusters) == (50, 50, 0)

    nodes = {*range(1000, 1015), *range(2000, 2031), *range(3001, 3008), *range(9001, 9011)}
    edges = (
        [(1000, i) for i in range(1001, 1015)]
        + [(i - 1, i) for i in range(2001, 2031)]
        + [(3001 + i, 3001 + ((i + 1) % 7)) for i in range(7)]
    )
    con.execute(
        "CREATE OR REPLACE TABLE cx_nodes (unique_id BIGINT); CREATE OR REPLACE TABLE cx_edges (unique_id_l BIGINT, unique_id_r BIGINT, match_weight DOUBLE)"
    )
    con.executemany("INSERT INTO cx_nodes VALUES (?)", [(n,) for n in nodes])
    con.executemany("INSERT INTO cx_edges VALUES (?, ?, 8.0)", edges)
    sc = cluster_predictions(con=con, scored_table="cx_edges", output_table="c_cx", input_tables=["cx_nodes"])
    assert (sc.total_records, sc.singletons, sc.multi_record_clusters, sc.max_cluster_size) == (len(nodes), 10, 3, 31)
    p = {x: x for x in nodes}

    def _find(x: int) -> int:
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    for u, v in edges:
        p[_find(u)] = _find(v)
    exp_g: dict[int, set[int]] = defaultdict(set)
    act_g: dict[Any, set[int]] = defaultdict(set)
    for x in p:
        exp_g[_find(x)].add(x)
    for cid, uid in con.execute("SELECT cluster_id, unique_id FROM c_cx").fetchall():
        act_g[cid].add(int(uid))
    assert {frozenset(v) for v in act_g.values()} == {frozenset(v) for v in exp_g.values()}
    con.execute(
        "CREATE OR REPLACE TABLE st_n (unique_id VARCHAR); INSERT INTO st_n VALUES ('a'),('b'),('c'),('s1'); CREATE OR REPLACE TABLE st_e (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO st_e VALUES ('a','b',2.5),('b','c',3.0)"
    )
    assert (
        cluster_predictions(con=con, scored_table="st_e", output_table="c_st", input_tables=["st_n"]).max_cluster_size,
        cluster_predictions(
            con=con, scored_table="st_e", threshold_match_weight=9.0, output_table="c_hi", input_tables=["st_n"]
        ).singletons,
    ) == (3, 4)
