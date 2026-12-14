"""Unit tests for JobManager lifecycle races, cancellation, store draining, error redaction, and ID reservation."""

from __future__ import annotations

import asyncio
import queue
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

import fused_engine.jobs.manager as manager_mod
from fused_engine.cache import cache, get_cache_size
from fused_engine.errors import FuseProblemError
from fused_engine.governor import LOW_MEMORY_THRESHOLD_BYTES
from fused_engine.jobs.events import EngineEvent, EventBus, event_bus
from fused_engine.jobs.manager import JobManager, _upsert_queued
from fused_engine.storage.models import Job
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path

    from fused_engine.jobs.context import JobContext


def test_queued_cancel_race_in_worker_loop(temp_project_store: ProjectStore) -> None:
    """Verify queued race cancellation in _worker_loop transitions SQLite row to cancelled and emits SSE."""
    st = temp_project_store
    jm = JobManager()
    gate_started = threading.Event()
    gate_release = threading.Event()
    cancelled_events: list[str] = []
    orig_pub = event_bus.publish_sync

    def _spy(et: str, d: dict[str, Any]) -> Any:
        if et == "job.cancelled" and (jid := d.get("job_id")):
            cancelled_events.append(str(jid))
        return orig_pub(et, d)

    def _gate_runner(_c: JobContext) -> None:
        gate_started.set()
        gate_release.wait(timeout=5.0)

    try:
        with patch.object(event_bus, "publish_sync", side_effect=_spy):
            jm.submit_job(st, "predict", {}, _gate_runner, job_id="j_gate")
            assert gate_started.wait(timeout=5.0)
            jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_race")
            assert jm.signal_cancel_flag("j_race") is True
            gate_release.set()
            assert jm.wait_for_job_idle("j_race", timeout=5.0)
            assert jm.wait_for_job_idle("j_gate", timeout=5.0)

        with st.get_sqlite_session() as s:
            raced = s.get(Job, "j_race")
            assert raced is not None
            assert raced.status == "cancelled"
        assert "j_race" in cancelled_events
    finally:
        gate_release.set()
        jm.shutdown()


def test_cancel_store_jobs_and_shutdown_cancel_sqlite_rows(temp_project_store: ProjectStore) -> None:
    """Verify cancel_store_jobs and shutdown cancel both active and queued jobs in SQLite."""
    st = temp_project_store
    jm = JobManager()
    s2_started = threading.Event()
    s2_release = threading.Event()
    sh_started = threading.Event()
    sh_release = threading.Event()

    def _hold(ctx: JobContext) -> None:
        s2_started.set()
        while not ctx.is_cancelled():
            s2_release.wait(timeout=0.02)

    def _hold_sh(ctx: JobContext) -> None:
        sh_started.set()
        while not ctx.is_cancelled():
            sh_release.wait(timeout=0.02)

    try:
        jm.submit_job(st, "predict", {}, _hold, job_id="j_cs_run")
        assert s2_started.wait(timeout=5.0)
        jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_cs_q")
        assert jm.cancel_store_jobs(st, timeout=5.0) is True
        assert not jm.has_store_jobs(st)
        with st.get_sqlite_session() as s:
            cs_run = s.get(Job, "j_cs_run")
            cs_q = s.get(Job, "j_cs_q")
            assert cs_run is not None
            assert cs_q is not None
            assert cs_run.status == "cancelled"
            assert cs_q.status == "cancelled"

        jm.submit_job(st, "predict", {}, _hold_sh, job_id="j_sh_run")
        assert sh_started.wait(timeout=5.0)
        jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_sh_q")
        jm.shutdown()
        sh_release.set()
        with st.get_sqlite_session() as s:
            sh_q = s.get(Job, "j_sh_q")
            sh_run = s.get(Job, "j_sh_run")
            assert sh_q is not None
            assert sh_run is not None
            assert sh_q.status == "cancelled"
            assert sh_run.status == "cancelled"
    finally:
        s2_release.set()
        sh_release.set()
        jm.shutdown()


def test_eta_cleared_across_terminal_and_resumed_transitions(temp_project_store: ProjectStore) -> None:
    """Verify eta_s is cleared on _mark_done, _upsert_queued, resume_job, _mark_job_status, and _cancel_in_db."""
    st = temp_project_store
    jm = JobManager()
    done_ev = threading.Event()

    def _eta_done(ctx: JobContext) -> None:
        ctx.report_progress(1, 2, eta_s=15, commit_db=True)
        done_ev.set()

    try:
        jm.submit_job(st, "predict", {}, _eta_done, job_id="j_eta")
        assert done_ev.wait(timeout=5.0)
        assert jm.wait_for_job_idle("j_eta", timeout=5.0)
        with st.get_sqlite_session() as s:
            j_eta = s.get(Job, "j_eta")
            assert j_eta is not None
            assert j_eta.status == "done"
            assert j_eta.eta_s is None
            j_eta.status = "failed"
            j_eta.eta_s = 99
            s.commit()

        _upsert_queued(st, "j_eta_up", "predict", {})
        with st.get_sqlite_session() as s:
            j_up = s.get(Job, "j_eta_up")
            assert j_up is not None
            j_up.eta_s = 77
            s.commit()
        _upsert_queued(st, "j_eta_up", "predict", {})
        with st.get_sqlite_session() as s:
            j_up_after = s.get(Job, "j_eta_up")
            assert j_up_after is not None
            assert j_up_after.eta_s is None

        with (
            patch("fused_engine.jobs.manager._resolve_runner", return_value=lambda _c: None),
            patch.object(jm, "_enqueue", return_value="j_eta"),
        ):
            jm.resume_job(st, "j_eta")
        with st.get_sqlite_session() as s:
            j_res = s.get(Job, "j_eta")
            assert j_res is not None
            assert j_res.status == "queued"
            assert j_res.eta_s is None

        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Job(id="j_eta_fail", kind="predict", params_json={}, status="running", eta_s=30),
                    Job(id="j_eta_canc", kind="predict", params_json={}, status="running", eta_s=45),
                    Job(id="j_eta_qcanc", kind="predict", params_json={}, status="queued", eta_s=60),
                ]
            )
            s.commit()
        assert jm._mark_job_status(st, "j_eta_fail", "failed", error="boom")
        assert jm._mark_job_status(st, "j_eta_canc", "cancelled")
        assert manager_mod._cancel_in_db(st, "j_eta_qcanc") == (True, "predict", 0.0, True)
        with st.get_sqlite_session() as s:
            term_jobs = [s.get(Job, jid) for jid in ("j_eta_fail", "j_eta_canc", "j_eta_qcanc")]
            assert [(r.status, r.eta_s) for r in term_jobs if r is not None] == [
                ("failed", None),
                ("cancelled", None),
                ("cancelled", None),
            ]
    finally:
        jm.shutdown()


def test_backpressure_evicts_non_terminal_before_terminal_and_redacts_job_error(
    temp_project_store: ProjectStore,
) -> None:
    """Verify put_subscriber_event evicts non-terminal job.step before terminal events and failed job errors are redacted."""
    q: asyncio.Queue[EngineEvent | None] = asyncio.Queue(maxsize=2)
    EventBus.put_subscriber_event(q, EngineEvent("job.done", {"job_id": "j1"}))
    EventBus.put_subscriber_event(q, EngineEvent("job.step", {"job_id": "j2"}))
    EventBus.put_subscriber_event(q, EngineEvent("job.failed", {"job_id": "j2"}))
    assert [it.event_type for it in (q.get_nowait(), q.get_nowait()) if it] == ["job.done", "job.failed"]

    EventBus.put_subscriber_event(q, EngineEvent("job.done", {"job_id": "j1"}))
    EventBus.put_subscriber_event(q, EngineEvent("job.cancelled", {"job_id": "j2"}))
    EventBus.put_subscriber_event(q, EngineEvent("job.failed", {"job_id": "j3"}))
    assert [it.event_type for it in (q.get_nowait(), q.get_nowait()) if it] == ["job.cancelled", "job.failed"]

    st = temp_project_store
    jm = JobManager()
    orig_pub = event_bus.publish_sync
    failed_events: list[dict[str, Any]] = []
    cancelled_events: list[dict[str, Any]] = []
    failed_ev = threading.Event()
    canc_ev = threading.Event()

    def _spy(et: str, d: dict[str, Any]) -> Any:
        if et == "job.failed" and d.get("job_id") == "j_fail_pii":
            failed_events.append(d)
            failed_ev.set()
        elif et == "job.cancelled" and d.get("job_id") == "j_canc_pii":
            cancelled_events.append(d)
            canc_ev.set()
        return orig_pub(et, d)

    def _failing_query(ctx: JobContext) -> None:
        ctx.get_duckdb_cursor().execute(
            "SELECT * FROM missing_tbl_xyz WHERE ssn = '999-88-7777' AND email = 'alice@secret.test' AND auth = 'Bearer super_secret_tok'"
        )

    def _cancel_with_pii_exc(ctx: JobContext) -> None:
        ctx.cancel_flag.set()
        raise RuntimeError(
            "SELECT * FROM tbl WHERE ssn = '999-88-7777' AND email = 'alice@secret.test' AND auth = 'Bearer super_secret_tok'"
        )

    try:
        with patch.object(event_bus, "publish_sync", side_effect=_spy):
            jm.submit_job(st, "predict", {}, _failing_query, job_id="j_fail_pii")
            assert failed_ev.wait(timeout=5.0)
            jm.submit_job(st, "predict", {}, _cancel_with_pii_exc, job_id="j_canc_pii")
            assert canc_ev.wait(timeout=5.0)
            assert jm.wait_for_job_idle("j_fail_pii", timeout=5.0)
            assert jm.wait_for_job_idle("j_canc_pii", timeout=5.0)

        with st.get_sqlite_session() as s:
            job = s.get(Job, "j_fail_pii")
            assert job is not None
            assert job.status == "failed"
            assert job.error is not None
            persisted_err = job.error
        for text_val in (
            persisted_err,
            str(failed_events[0].get("error") or ""),
            str(failed_events[0].get("message") or ""),
            str(cancelled_events[0].get("message") or ""),
        ):
            assert "999-88-7777" not in text_val
            assert "alice@secret.test" not in text_val
            assert "super_secret_tok" not in text_val
    finally:
        jm.shutdown()


def test_prestart_cancel_race_emits_job_cancelled_sse(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cancel_job racing between prestart check and running transition emits job.cancelled SSE and does not run job."""
    st = temp_project_store
    jm = JobManager()
    in_window = threading.Event()
    cancel_ev_set = threading.Event()
    worker_done = threading.Event()
    seen_events: dict[str, list[dict[str, Any]]] = {"job.cancelled": [], "job.started": []}
    cancel_results: list[bool] = []
    executed = False
    orig_pub = event_bus.publish_sync
    orig_cancel_in_db = manager_mod._cancel_in_db
    orig_apply_gov = st.apply_governor_limits

    def _spy_pub(et: str, d: dict[str, Any]) -> Any:
        if d.get("job_id") == "j_pre_race" and et in seen_events:
            seen_events[et].append(d)
        return orig_pub(et, d)

    def _paused_apply_gov() -> None:
        orig_apply_gov()
        in_window.set()
        cancel_ev_set.wait(timeout=5.0)

    def _raced_cancel_in_db(store: ProjectStore, jid: str) -> tuple[bool, str, float, bool]:
        if jid == "j_pre_race" and threading.current_thread().name != "JobWorker":
            cancel_ev_set.set()
            worker_done.wait(timeout=5.0)
        return orig_cancel_in_db(store, jid)

    def _never_run(_ctx: JobContext) -> None:
        nonlocal executed
        executed = True

    try:
        monkeypatch.setattr(st, "apply_governor_limits", _paused_apply_gov)
        monkeypatch.setattr(manager_mod, "_cancel_in_db", _raced_cancel_in_db)
        with patch.object(event_bus, "publish_sync", side_effect=_spy_pub):
            jm.submit_job(st, "predict", {}, _never_run, job_id="j_pre_race")
            assert in_window.wait(timeout=5.0)
            t = threading.Thread(target=lambda: cancel_results.append(jm.cancel_job("j_pre_race")))
            t.start()
            assert jm.wait_for_job_idle("j_pre_race", timeout=5.0)
            worker_done.set()
            t.join(timeout=5.0)

        assert not executed
        assert seen_events["job.started"] == []
        assert len(seen_events["job.cancelled"]) == 1
        assert cancel_results == [True]
        with st.get_sqlite_session() as s:
            j = s.get(Job, "j_pre_race")
            assert j is not None
            assert j.status == "cancelled"
    finally:
        cancel_ev_set.set()
        worker_done.set()
        jm.shutdown()


def test_submit_job_id_reservation_race(temp_project_store: ProjectStore) -> None:
    """Verify ID reservation prevents concurrent submit_job SQLite races."""
    st = temp_project_store
    jm = JobManager(active_wait_timeout_s=0.05)
    in_upsert = threading.Event()
    release_upsert = threading.Event()
    orig_upsert = manager_mod._upsert_queued
    upsert_calls = 0

    def _gated_upsert(store: ProjectStore, jid: str, kind: str, params: dict[str, Any]) -> None:
        nonlocal upsert_calls
        upsert_calls += 1
        orig_upsert(store, jid, kind, params)
        in_upsert.set()
        release_upsert.wait(timeout=5.0)

    try:
        with patch.object(manager_mod, "_upsert_queued", side_effect=_gated_upsert):
            t_sub = threading.Thread(target=lambda: jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_sub_r"))
            t_sub.start()
            assert in_upsert.wait(timeout=5.0)
            assert jm.is_job_id_free("j_sub_r") is False
            with pytest.raises(FuseProblemError) as sub_exc:
                jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_sub_r")
            assert sub_exc.value.status_code == 409
            assert sub_exc.value.code == "JOB_ALREADY_ACTIVE"
            assert upsert_calls == 1
            release_upsert.set()
            t_sub.join(timeout=5.0)
            assert jm.wait_for_job_idle("j_sub_r", timeout=5.0)
    finally:
        release_upsert.set()
        jm.shutdown()


def test_resume_job_id_reservation_race_and_active_guard(temp_project_store: ProjectStore) -> None:
    """Verify ID reservation prevents concurrent resume_job races and blocks resuming active jobs."""
    st = temp_project_store
    jm = JobManager(active_wait_timeout_s=0.05)
    in_resolve = threading.Event()
    release_resolve = threading.Event()
    act_started = threading.Event()
    act_release = threading.Event()

    def _gated_resolve(_kind: str, _params: Any = None) -> Any:
        in_resolve.set()
        release_resolve.wait(timeout=5.0)
        return lambda _c: None

    def _hold_act(_ctx: JobContext) -> None:
        act_started.set()
        act_release.wait(timeout=5.0)

    try:
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_res_r", kind="predict", params_json={}, status="failed"))
            s.commit()

        with patch.object(manager_mod, "_resolve_runner", side_effect=_gated_resolve):
            t_res = threading.Thread(target=lambda: jm.resume_job(st, "j_res_r"))
            t_res.start()
            assert in_resolve.wait(timeout=5.0)
            assert jm.is_job_id_free("j_res_r") is False
            with pytest.raises(FuseProblemError) as res_exc:
                jm.resume_job(st, "j_res_r")
            assert res_exc.value.status_code == 409
            assert res_exc.value.code == "JOB_ALREADY_ACTIVE"
            release_resolve.set()
            t_res.join(timeout=5.0)
            assert jm.wait_for_job_idle("j_res_r", timeout=5.0)

        with pytest.raises(ValueError, match="not found"):
            jm.resume_job(st, "missing_res_id")
        assert jm.is_job_id_free("missing_res_id") is True

        jm.submit_job(st, "predict", {}, _hold_act, job_id="j_act_guard")
        assert act_started.wait(timeout=5.0)
        with pytest.raises(FuseProblemError) as act_exc:
            jm.resume_job(st, "j_act_guard")
        assert act_exc.value.status_code == 409
        assert act_exc.value.code == "JOB_ALREADY_ACTIVE"
    finally:
        release_resolve.set()
        act_release.set()
        jm.shutdown()


def test_worker_loop_prestart_failure_sse_and_prestart_low_memory(temp_project_store: ProjectStore) -> None:
    """Verify _worker_loop emits redacted job.failed on pre-run exceptions and invalidates cache on pre-run low memory."""
    st = temp_project_store
    jm = JobManager()
    orig_pub = event_bus.publish_sync
    done_ev = threading.Event()
    failed_ev = threading.Event()
    lowm_events: list[tuple[str, dict[str, Any]]] = []
    failed_events: list[dict[str, Any]] = []
    cache_sizes_in_runner: list[int] = []

    @cache(expire=60, namespace="pre_lowm")
    def _seed_cache_entry(val: str) -> str:
        return val

    def _spy(et: str, d: dict[str, Any]) -> Any:
        if d.get("job_id") == "j_pre_lowm":
            lowm_events.append((et, d))
            if et == "job.done":
                done_ev.set()
        elif et == "job.failed" and d.get("job_id") == "j_pre_boom":
            failed_events.append(d)
            failed_ev.set()
        return orig_pub(et, d)

    try:
        assert _seed_cache_entry("cached") == "cached"
        assert get_cache_size() >= 1
        with (
            patch.object(event_bus, "publish_sync", side_effect=_spy),
            patch.object(st.governor, "is_low_memory", return_value=True),
        ):
            jm.submit_job(
                st, "predict", {}, lambda _c: cache_sizes_in_runner.append(get_cache_size()), job_id="j_pre_lowm"
            )
            assert done_ev.wait(timeout=5.0)
            assert jm.wait_for_job_idle("j_pre_lowm", timeout=5.0)

        assert cache_sizes_in_runner == [0]
        assert [et for et, _ in lowm_events] == ["job.queued", "governor.low_memory", "job.started", "job.done"]
        assert lowm_events[1][1]["threshold_bytes"] == LOW_MEMORY_THRESHOLD_BYTES

        boom = RuntimeError("SELECT * FROM secret_tbl WHERE ssn = '999-88-7777' AND email = 'eve@secret.test'")
        with (
            patch.object(event_bus, "publish_sync", side_effect=_spy),
            patch.object(manager_mod, "JobContext", side_effect=boom),
        ):
            jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_pre_boom")
            assert failed_ev.wait(timeout=5.0)
            assert jm.wait_for_job_idle("j_pre_boom", timeout=5.0)

        with st.get_sqlite_session() as s:
            j = s.get(Job, "j_pre_boom")
            assert j is not None
            assert j.status == "failed"
            assert j.error is not None
            db_err = j.error
        assert len(failed_events) == 1
        assert failed_events[0]["kind"] == "predict"
        for txt in (db_err, str(failed_events[0].get("error", "")), str(failed_events[0].get("message", ""))):
            assert "Internal worker loop error:" in txt
            assert "999-88-7777" not in txt
            assert "eve@secret.test" not in txt
    finally:
        jm.shutdown()


def test_execute_ctx_invalidates_cache_on_failed_and_cancelled_jobs(temp_project_store: ProjectStore) -> None:
    """Verify JobManager._execute_ctx invalidates @cache in finally when a job fails or is cancelled."""
    from fused_engine.jobs.context import JobCancelledException

    st = temp_project_store
    jm = JobManager()

    @cache(expire=60, namespace="fail_canc_cache")
    def _cached_val(key: str) -> str:
        return key

    try:
        assert _cached_val("before_fail") == "before_fail"
        assert get_cache_size() >= 1
        jm.submit_job(
            st, "predict", {}, lambda _c: (_ for _ in ()).throw(RuntimeError("runner failed")), job_id="j_cache_fail"
        )
        assert jm.wait_for_job_idle("j_cache_fail", timeout=5.0)
        assert get_cache_size() == 0

        assert _cached_val("before_cancel") == "before_cancel"
        assert get_cache_size() >= 1
        jm.submit_job(
            st,
            "predict",
            {},
            lambda _c: (_ for _ in ()).throw(JobCancelledException("runner cancelled")),
            job_id="j_cache_canc",
        )
        assert jm.wait_for_job_idle("j_cache_canc", timeout=5.0)
        assert get_cache_size() == 0
    finally:
        jm.shutdown()


def test_resume_interrupted_export_jobs_across_csv_parquet_clusters_and_excel(temp_project_store: ProjectStore) -> None:
    """Verify resuming interrupted export jobs dispatches CSV/Parquet pairs to run_export_job and clusters/Excel to execute_clusters_export_job."""
    import pyarrow.parquet as pq

    st = temp_project_store
    con = st.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE src_people AS SELECT 1 AS __row, '1' AS unique_id, 'Ada' AS first_name UNION ALL SELECT 2, '2', 'Ada'; "
        "CREATE OR REPLACE TABLE scored_pairs AS SELECT '1' AS unique_id_l, '2' AS unique_id_r, 5.5 AS match_weight, 0.98 AS match_probability; "
        "CREATE OR REPLACE TABLE clusters AS SELECT 'c1' AS cluster_id, '1' AS unique_id UNION ALL SELECT 'c1', '2';"
    )
    st.write_config({**st.read_config(), "sources": [{"name": "people", "unique_id_col": "unique_id"}]})

    cases = [
        ("exp_res_csv", {"export_type": "pairs", "format": "csv", "destination_path": "resumed_pairs.csv"}),
        ("exp_res_pq", {"export_type": "pairs", "format": "parquet", "destination_path": "resumed_pairs.parquet"}),
        (
            "exp_res_cls",
            {"export_type": "clusters", "format": "parquet", "destination_path": "resumed_clusters.parquet"},
        ),
        ("exp_res_xlsx", {"export_type": "excel", "format": "xlsx", "destination_path": "resumed_clusters.xlsx"}),
    ]
    with st.get_sqlite_session() as s:
        for jid, params in cases:
            s.add(Job(id=jid, kind="export", params_json=params, status="interrupted"))
        s.commit()

    jm = JobManager()
    try:
        for jid, _ in cases:
            assert jm.resume_job(st, jid) == jid
        for jid, _ in cases:
            assert jm.wait_for_job_idle(jid, timeout=10.0)

        with st.get_sqlite_session() as s:
            for jid, _ in cases:
                row = s.get(Job, jid)
                assert row is not None
                assert row.status == "done", f"{jid} failed: {row.error}"
    finally:
        jm.shutdown()

    assert (st.exports_dir / "resumed_pairs.csv").is_file()
    assert pq.read_metadata(st.exports_dir / "resumed_pairs.parquet").num_rows == 1
    cls_tbl = pq.read_table(st.exports_dir / "resumed_clusters.parquet")
    assert cls_tbl.num_rows == 2
    assert {"cluster_id", "unique_id", "min_weight", "max_weight", "mean_weight"} <= set(cls_tbl.column_names)
    assert (st.exports_dir / "resumed_clusters.xlsx").is_file()


def test_worker_releases_lock_across_mark_status_and_runs_cleanup_once(temp_project_store: ProjectStore) -> None:
    """Verify _worker_loop does not hold JobManager._lock during _mark_job_status and _execute_ctx runs cleanup/cache invalidation once."""
    from fused_engine.cache import invalidate_cache_sync as orig_inv
    from fused_engine.jobs.context import JobCancelledException, JobContext

    st = temp_project_store
    jm = JobManager()
    in_mark = threading.Event()
    release_mark = threading.Event()
    orig_mark = jm._mark_job_status
    lock_free_during_mark: list[bool] = []

    def _slow_mark(store: ProjectStore, job_id: str, status: str, **kw: Any) -> bool:
        if job_id == "j_no_hold" and status == "running":
            in_mark.set()
            release_mark.wait(timeout=5.0)
        return orig_mark(store, job_id, status, **kw)

    cleanup_counts: dict[str, int] = {"done": 0, "fail": 0, "canc": 0}
    inv_counts = 0
    orig_cleanup = JobContext.cleanup

    def _spy_cleanup(self_ctx: JobContext) -> None:
        if self_ctx.job_id in cleanup_counts:
            cleanup_counts[self_ctx.job_id] += 1
        orig_cleanup(self_ctx)

    def _spy_inv(ns: str | None = None) -> int:
        nonlocal inv_counts
        inv_counts += 1
        return orig_inv(ns)

    try:
        with patch.object(jm, "_mark_job_status", side_effect=_slow_mark):
            jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_no_hold")
            assert in_mark.wait(timeout=5.0)
            t_probe = threading.Thread(target=lambda: lock_free_during_mark.append(jm.is_job_tracked("j_no_hold")))
            t_probe.start()
            t_probe.join(timeout=0.5)
            assert not t_probe.is_alive()
            assert lock_free_during_mark == [True]
            release_mark.set()
            assert jm.wait_for_job_idle("j_no_hold", timeout=5.0)

        inv_counts = 0
        with (
            patch.object(st.governor, "is_low_memory", return_value=False),
            patch.object(JobContext, "cleanup", _spy_cleanup),
            patch.object(manager_mod, "invalidate_cache_sync", side_effect=_spy_inv),
        ):
            jm.submit_job(st, "predict", {}, lambda _c: None, job_id="done")
            jm.submit_job(st, "predict", {}, lambda _c: (_ for _ in ()).throw(RuntimeError("boom")), job_id="fail")
            jm.submit_job(
                st, "predict", {}, lambda _c: (_ for _ in ()).throw(JobCancelledException("stop")), job_id="canc"
            )
            for jid in ("done", "fail", "canc"):
                assert jm.wait_for_job_idle(jid, timeout=5.0)
        assert cleanup_counts == {"done": 1, "fail": 1, "canc": 1}
        assert inv_counts == 3
    finally:
        release_mark.set()
        jm.shutdown()


def test_cancel_and_resume_in_worker_handoff_window_completes_resumed_job(temp_project_store: ProjectStore) -> None:
    """Verify cancelling + resuming a job between lock release and _mark_job_status('running') runs the resumed attempt cleanly."""
    st = temp_project_store
    jm = JobManager()
    orig_mark = jm._mark_job_status
    first_attempt_intercepted = False
    first_mark_results: list[bool] = []
    executed_attempts: list[str] = []

    def _race_handoff_mark(store: ProjectStore, job_id: str, status: str, **kw: Any) -> bool:
        nonlocal first_attempt_intercepted
        if job_id == "j_handoff" and status == "running" and not first_attempt_intercepted:
            first_attempt_intercepted = True
            assert jm.cancel_job("j_handoff") is True
            assert jm.resume_job(store, "j_handoff") == "j_handoff"
            res = orig_mark(store, job_id, status, **kw)
            first_mark_results.append(res)
            return res
        return orig_mark(store, job_id, status, **kw)

    def _fake_predict(ctx: Any) -> None:
        executed_attempts.append(ctx.job_id)

    try:
        with (
            patch.object(jm, "_mark_job_status", side_effect=_race_handoff_mark),
            patch("fused_engine.predict.run_predict_job", _fake_predict),
        ):
            jm.submit_job(st, "predict", {}, _fake_predict, job_id="j_handoff")
            assert jm.wait_for_job_idle("j_handoff", timeout=5.0)
        assert first_mark_results == [False]
        assert executed_attempts == ["j_handoff"]
        with st.get_sqlite_session() as s:
            j = s.get(Job, "j_handoff")
            assert j is not None
            assert j.status == "done"
            assert j.progress == 1.0

        # Direct transition guard boundary checks (_can_transition_job & _mark_job_status)
        set_ev = threading.Event()
        set_ev.set()
        clear_ev = threading.Event()
        assert JobManager._can_transition_job(None, "running", None) is False
        assert (
            JobManager._can_transition_job(
                Job(id="x", kind="predict", params_json={}, status="queued"), "running", set_ev
            )
            is False
        )
        assert (
            JobManager._can_transition_job(
                Job(id="x", kind="predict", params_json={}, status="queued"), "running", clear_ev
            )
            is True
        )
        for non_q in ("running", "cancelled", "done", "failed", "interrupted"):
            assert (
                JobManager._can_transition_job(
                    Job(id="x", kind="predict", params_json={}, status=non_q), "running", None
                )
                is False
            )
        assert (
            JobManager._can_transition_job(
                Job(id="x", kind="predict", params_json={}, status="running"), "failed", set_ev
            )
            is False
        )
        assert (
            JobManager._can_transition_job(
                Job(id="x", kind="predict", params_json={}, status="running"), "failed", clear_ev
            )
            is True
        )
        assert (
            JobManager._can_transition_job(
                Job(id="x", kind="predict", params_json={}, status="cancelled"), "failed", None
            )
            is False
        )
        assert (
            JobManager._can_transition_job(Job(id="x", kind="predict", params_json={}, status="done"), "failed", None)
            is False
        )
    finally:
        jm.shutdown()


def test_f058_submit_and_resume_reject_closed_or_closing_store(tmp_path: Path) -> None:
    """Verify F-058: submit_job and resume_job reject closed or closing stores without recreating SQLite."""
    from fused_engine.storage.store import ProjectStoreClosedError

    jm = JobManager()
    st = ProjectStore.open_project(tmp_path / "f058_jm")
    try:
        with st.uow() as s:
            s.add(Job(id="j_res_closed", kind="predict", params_json={}, status="interrupted"))
        with jm.closing_store(st):
            with pytest.raises(ProjectStoreClosedError):
                jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_during_close")
            with pytest.raises(ProjectStoreClosedError):
                jm.resume_job(st, "j_res_closed")
        st.close()
        with pytest.raises(ProjectStoreClosedError):
            jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_after_close")
        with pytest.raises(ProjectStoreClosedError):
            jm.resume_job(st, "j_res_closed")
        assert st._sqlite_engine is None
    finally:
        jm.shutdown()


def test_f108_cancel_job_returns_true_when_worker_commits_cancel_before_db_check(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-108: cancel_job returns True (not false-negative False) when JobWorker commits status='cancelled' before _cancel_in_db runs."""
    st = temp_project_store
    jm = JobManager()
    started = threading.Event()
    worker_cancelled = threading.Event()
    orig_cancel_in_db = manager_mod._cancel_in_db

    def _running_runner(ctx: JobContext) -> None:
        started.set()
        assert ctx.cancel_flag.wait(timeout=5.0)
        ctx.check_cancelled()

    def _delayed_cancel_in_db(store: ProjectStore, jid: str) -> tuple[bool, str, float, bool]:
        if jid == "j_f108":
            assert worker_cancelled.wait(timeout=5.0)
        return orig_cancel_in_db(store, jid)

    try:
        jm.submit_job(st, "predict", {}, _running_runner, job_id="j_f108")
        assert started.wait(timeout=5.0)
        monkeypatch.setattr(manager_mod, "_cancel_in_db", _delayed_cancel_in_db)

        results: list[bool] = []
        t = threading.Thread(target=lambda: results.append(jm.cancel_job("j_f108")))
        t.start()
        assert jm.wait_for_job_idle("j_f108", timeout=5.0)
        worker_cancelled.set()
        t.join(timeout=5.0)

        assert results == [True]
        assert jm.cancel_job("j_f108") is False
        with st.get_sqlite_session() as s:
            j = s.get(Job, "j_f108")
            assert j is not None
            assert j.status == "cancelled"
    finally:
        worker_cancelled.set()
        jm.shutdown()


def test_job_manager_active_isolation_pending_store_and_timeouts(temp_project_store: ProjectStore) -> None:
    """Verify active job ID isolation, _pending_stores/_active_ctx store checks, timeout defaults, and cancel status guards."""
    st = temp_project_store
    jm = JobManager()
    started = threading.Event()
    release = threading.Event()

    def _hold(_ctx: JobContext) -> None:
        started.set()
        release.wait(timeout=5.0)

    try:
        assert jm._effective_wait_timeout() == 2.0
        assert JobManager(active_wait_timeout_s=0.15)._effective_wait_timeout() == 0.15
        assert jm.signal_cancel_flag("missing_job") is False

        jm.submit_job(st, "predict", {}, _hold, job_id="j_mid")
        assert started.wait(timeout=5.0)
        assert jm.wait_for_store_idle(st, timeout=0.02) is False
        assert jm.is_job_id_free("aaa") is True
        assert jm.is_job_id_free("zzz") is True
        assert jm.is_job_id_free("j_mid") is False
        assert jm.is_job_tracked("aaa") is False
        assert jm.is_job_tracked("zzz") is False
        assert jm.is_job_tracked("j_mid") is True
        assert jm.cancel_job("aaa") is False
        assert jm.cancel_job("zzz") is False

        jm._cleanup_active("aaa")
        jm._cleanup_active("zzz")
        jm._cleanup_active("j_mid", threading.Event())
        assert jm.is_job_tracked("j_mid") is True
        assert jm.has_store_jobs(st) is True

        release.set()
        assert jm.wait_for_job_idle("j_mid", timeout=5.0)

        with jm._reserve_id("j_pend_only", st):
            assert jm.has_store_jobs(st) is True
        assert jm.has_store_jobs(st) is False

        fake_ctx = SimpleNamespace(job_id="j_ctx_only", store=st, cancel=lambda: None)
        jm._active_context = fake_ctx
        assert jm.has_store_jobs(st) is True
        assert jm.cancel_store_jobs(st, timeout=0.02) is False
        jm._active_context = None

        jm._job_stores["j_failed_db"] = st
        jm._cancel_events["j_failed_db"] = threading.Event()
        with (
            patch.object(manager_mod, "_cancel_in_db", return_value=(False, "predict", 0.5, False)),
            patch.object(manager_mod, "_job_status_in_db", return_value="failed"),
        ):
            assert jm.cancel_job("j_failed_db") is False
    finally:
        release.set()
        jm.shutdown()


def test_job_manager_permanent_shutdown_reset_worker_empty_timeout_and_duck_store(
    temp_project_store: ProjectStore,
) -> None:
    """Verify shutdown(permanent=True)/reset(), _worker_loop Empty continue + empty-jid break, resume progress reset, and duck-typed store."""
    work_q: queue.Queue[Any] = queue.Queue()
    jm = JobManager(work_queue=work_q)
    st = temp_project_store
    st_duck = SimpleNamespace(
        project_dir=st.project_dir,
        in_memory=False,
        logs_dir=st.logs_dir,
        governor=st.governor,
        get_sqlite_session=st.get_sqlite_session,
        apply_governor_limits=st.apply_governor_limits,
        clean_orphan_spills=st.clean_orphan_spills,
    )
    try:
        jm.submit_job(st_duck, "predict", {}, lambda _c: None, job_id="j_duck")  # type: ignore[arg-type]
        assert jm.wait_for_job_idle("j_duck", timeout=5.0)

        with st.get_sqlite_session() as s:
            j = s.get(Job, "j_duck")
            assert j is not None
            j.status = "failed"
            j.progress = 0.65
            s.commit()

        with (
            patch("fused_engine.jobs.manager._resolve_runner", return_value=lambda _c: None),
            patch.object(jm, "_enqueue", return_value="j_duck"),
        ):
            jm.resume_job(st, "j_duck")
        with st.get_sqlite_session() as s:
            j_res = s.get(Job, "j_duck")
            assert j_res is not None
            assert j_res.progress == 0.0

        jm.shutdown(permanent=True)
        with pytest.raises(FuseProblemError) as exc_perm:
            jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_perm_blocked")
        assert exc_perm.value.status_code == 409
        assert exc_perm.value.code == "JOB_WORKER_SHUTTING_DOWN"

        jm.reset()
        ran: list[str] = []
        stop_ev = threading.Event()
        calls = [0]

        def _q_get(timeout: float = 0.2) -> Any:
            calls[0] += 1
            if calls[0] == 1:
                raise queue.Empty
            if calls[0] == 2:
                return ("j_loop_ok", lambda _c: ran.append("ok"), st, threading.Event())
            return ("", lambda _c: None, st, threading.Event())

        with (
            patch.object(work_q, "get", side_effect=_q_get),
            patch.object(jm, "_run_worker_item", side_effect=lambda jid, _r, _s, _e: ran.append(jid)),
        ):
            jm._worker_loop(stop_ev)
        assert ran == ["j_loop_ok"]

        ev_null = threading.Event()
        work_q.put(("", lambda _c: None, st, threading.Event()))
        work_q.put(("j_null_store", lambda _c: None, None, ev_null))
        drained: list[Any] = jm._drain_pending_queue()
        assert drained == [("j_null_store", None, ev_null)]
        work_q.put(("j_null_store2", lambda _c: None, None, ev_null))
        jm._cancel_drained_queue()
        assert ev_null.is_set() is True
    finally:
        jm.shutdown()


def test_events_norm_project_id_engine_event_and_replay_boundaries() -> None:
    """Cover jobs/events.py EngineEvent, _norm_project_id, clear_buffer=False, and replay gap boundaries."""
    import json

    ev_dup = EngineEvent("job.done", {"project_id": "inner_p"}, seq=1, project_id="outer_p")
    sse_dup = ev_dup.to_sse_event()
    assert sse_dup.id == "1"
    assert sse_dup.data is not None
    assert json.loads(sse_dup.data)["project_id"] == "inner_p"
    assert EngineEvent("job.step", {}, seq=0).to_sse_event().id is None

    bus_def = EventBus()
    assert bus_def._queue_maxsize == 256
    assert bus_def._ring_buffer.maxlen == 256

    bus = EventBus(replay_buffer_size=3)
    bus.set_active_project("  /Work/ProjA/  ")
    e1 = bus.publish_sync("job.step", {"job_id": "j1"}, project_id="/work/proja")
    e2 = bus.publish_sync("job.step", {}, project_id="   ")
    assert e2.project_id is None
    bus.set_active_project("/work/projb", clear_buffer=False)
    assert len(bus._ring_buffer) == 2

    e3 = bus.publish_sync("job.step", {"job_id": "j2"}, project_id="/work/projb")
    assert bus.get_replay_window(None) == ([], False)
    assert bus.get_replay_window(" 1 ") == ([e2, e3], False)
    replayed_no_gap, gap0 = bus.get_replay_window(0, job_id="j1", project_id="/work/proja")
    assert gap0 is False
    assert [ev.seq for ev in replayed_no_gap] == [e1.seq, e2.seq]

    e4 = bus.publish_sync("job.step", {"job_id": "j1"}, project_id="/work/projb")
    replayed_gap, gap1 = bus.get_replay_window(0)
    assert gap1 is True
    assert [ev.seq for ev in replayed_gap] == [e2.seq, e3.seq, e4.seq]
    assert bus.get_replay_window(1) == ([e2, e3, e4], False)

    bus.set_active_project("/work/projc", clear_buffer=True)
    assert bus.get_replay_window(0) == ([], True)
    assert bus.get_replay_window(e4.seq) == ([], False)


@pytest.mark.asyncio
async def test_events_subscribe_empty_resync_nonrunning_loop_and_publish_job_extra() -> None:
    """Cover subscribe_events empty-buffer resync, loop exit on _shutting_down, non-running loop, and publish_job_event extras."""
    import fused_engine.jobs.events as events_mod

    bus = EventBus(replay_buffer_size=2)
    bus.publish_sync("job.progress", {"job_id": "j1"})
    bus.publish_sync("job.progress", {"job_id": "j2"})
    bus.publish_sync("job.progress", {"job_id": "j3"})
    bus.set_active_project("proj_x", clear_buffer=True)

    seen_resync: list[EngineEvent] = []
    async for ev in bus.subscribe_events(last_event_id=0):
        seen_resync.append(ev)
        bus._shutting_down = True
    assert len(seen_resync) == 1
    assert seen_resync[0].event_type == "engine.resync"
    assert seen_resync[0].data["oldest_available_seq"] is None
    bus.reset()

    stopped_calls: list[Any] = []
    fake_loop = SimpleNamespace(
        is_running=lambda: False, is_closed=lambda: False, call_soon_threadsafe=lambda *a: stopped_calls.append(a)
    )
    sub = events_mod._Subscriber(asyncio.Queue(), fake_loop, None, None)  # type: ignore[arg-type]
    bus._subscribers.add(sub)
    bus.publish_sync("job.step", {"job_id": "j_skip"})
    bus.shutdown()
    assert stopped_calls == []

    bus.reset()
    ev_job = bus.publish_job_event(
        "job.progress", "j_ex", "predict", 0.5, "half", project_id="p_kw", units_done=5, custom_tag="t1"
    )
    assert ev_job.data["units_done"] == 5
    assert ev_job.data["custom_tag"] == "t1"
    assert ev_job.data["project_id"] == "p_kw"


def test_events_bus_project_scoping_replay_gaps_and_job_defaults() -> None:
    """Kill surviving EventBus mutants in project scoping, empty-buffer replay gap math, keyword args, and payload defaults."""
    import json

    ev_default = EngineEvent("job.step", {})
    assert ev_default.seq == 0
    assert ev_default.to_sse_event().id is None
    assert EngineEvent("job.step", {}, seq=-1).to_sse_event().id is None

    sse_pid = EngineEvent("job.step", {"a": 1}, seq=1, project_id="proj_p").to_sse_event()
    assert sse_pid.data is not None
    assert json.loads(sse_pid.data)["project_id"] == "proj_p"

    bus = EventBus(replay_buffer_size=4)
    bus.set_active_project(project_id="proj_a")
    assert bus.active_project_id == "proj_a"

    e1 = bus.publish_sync(event_type="job.step", data={"job_id": "j1"}, project_id="proj_a")
    assert e1.data["project_id"] == "proj_a"
    e_no_pid = bus.publish_sync("job.step", {"job_id": "j1"}, project_id=None)
    assert "project_id" not in e_no_pid.data

    assert bus.get_replay_events(0) == [e1, e_no_pid]
    assert bus.get_replay_window("not-an-int") == ([], False)
    assert bus.get_replay_window(-1) == ([], False)

    # Empty buffer after clear_buffer=True default with seq_head=3 (odd) and min_seq=2
    bus.publish_sync("job.step", {"job_id": "j1"})
    bus.set_active_project("proj_b")
    assert bus.get_replay_window(2) == ([], True)
    assert bus.get_replay_window(3) == ([], False)

    # Event for proj_z (> proj_b) must be treated as stale and excluded from replay
    stale_ev = bus.publish_sync("job.step", {"job_id": "j2"}, project_id="proj_z")
    assert bus.get_replay_window(0, project_id="proj_b") == ([], True)
    assert stale_ev.seq == 4

    ev_job_def = bus.publish_job_event("job.started", job_id="j_def")
    assert ev_job_def.data["progress"] == 0.0
    assert "units_done" not in ev_job_def.data
    assert "project_id" not in ev_job_def.data


@pytest.mark.asyncio
async def test_events_subscribe_live_resync_sentinel_and_backpressure_eviction() -> None:
    """Cover subscribe_events live stream, project resync metadata, _should_deliver, sentinel break, and progress eviction."""
    import fused_engine.jobs.events as events_mod

    bus = EventBus(replay_buffer_size=2)
    bus.shutdown()
    assert [ev async for ev in bus.subscribe_events()] == []
    bus.reset()

    bus.set_active_project("act_p")
    for idx in range(3):
        bus.publish_sync("job.progress", {"job_id": f"j{idx}"}, project_id="sub_p")

    seen: list[EngineEvent] = []

    async def _consume() -> None:
        async for ev in bus.subscribe_events(job_id="j_target", last_event_id=0, project_id="sub_p"):
            seen.append(ev)
            if ev.event_type == "job.done":
                break

    task = asyncio.create_task(_consume())
    await asyncio.sleep(0)
    assert seen
    assert seen[0].event_type == "engine.resync"
    assert seen[0].project_id == "sub_p"
    assert seen[0].data["last_event_id"] == "0"

    bus.publish_sync("job.progress", {"job_id": "j_other"}, project_id="sub_p")
    bus.publish_sync("job.progress", {"job_id": "j_target"}, project_id="other_p")
    bus.publish_sync("job.done", {"job_id": "j_target"}, project_id="sub_p")
    await asyncio.wait_for(task, timeout=2.0)
    assert [e.event_type for e in seen] == ["engine.resync", "job.done"]

    # Sentinel None breaks out of subscribe_events even if trailing event exists, and shutdown wakes running loop
    bus2 = EventBus()
    gen = bus2.subscribe_events()
    t2 = asyncio.create_task(gen.__anext__())
    await asyncio.sleep(0)
    sub_obj = next(iter(bus2._subscribers))
    sub_obj.queue.put_nowait(None)
    sub_obj.queue.put_nowait(EngineEvent("job.done", {"job_id": "after_none"}, seq=99))
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(t2, timeout=2.0)

    broken_loop = SimpleNamespace(
        is_running=lambda: True,
        is_closed=lambda: False,
        call_soon_threadsafe=lambda *_a: (_ for _ in ()).throw(RuntimeError("loop closed")),
    )
    bus2._subscribers.add(events_mod._Subscriber(asyncio.Queue(), broken_loop, None, None))  # type: ignore[arg-type]
    bus2.publish_sync("job.step", {"job_id": "j_err"})

    gen_shut = bus2.subscribe_events()
    t_shut = asyncio.create_task(gen_shut.__anext__())
    await asyncio.sleep(0)
    bus2.shutdown()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(t_shut, timeout=2.0)

    # Backpressure evicts job.progress (even non-interned) before job.step (> "job.progress")
    q: asyncio.Queue[EngineEvent | None] = asyncio.Queue(maxsize=2)
    prog_str = "".join(["job", ".", "progress"])
    EventBus.put_subscriber_event(q, EngineEvent("job.step", {"job_id": "j1"}))
    EventBus.put_subscriber_event(q, EngineEvent(prog_str, {"job_id": "j2"}))
    EventBus.put_subscriber_event(q, EngineEvent("job.step", {"job_id": "j3"}))
    kept = [it.data["job_id"] for it in (q.get_nowait(), q.get_nowait()) if it]
    assert kept == ["j1", "j3"]
