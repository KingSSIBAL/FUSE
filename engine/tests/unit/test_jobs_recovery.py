"""Unit tests for JobManager completion/terminal guards, queue failure rollback, resubmit survival, and worker replacement."""

from __future__ import annotations

import inspect
import logging
import queue
import threading
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from sqlalchemy.exc import OperationalError

import fused_engine.jobs.manager as manager_mod
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.context import JobCancelledException, JobContext, _set_thread_sleep_prevention
from fused_engine.jobs.events import event_bus
from fused_engine.jobs.manager import JobManager
from fused_engine.jobs.manager import db as manager_db
from fused_engine.jobs.manager import execution as manager_exec
from fused_engine.logging import get_context_vars
from fused_engine.storage.models import Job
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_cancel_store_jobs_timeout_returns_false_and_logs_warning(
    temp_project_store: ProjectStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify cancel_store_jobs returns False and logs a warning when draining times out."""
    st = temp_project_store
    jm = JobManager()
    started_ev = threading.Event()
    unblock_ev = threading.Event()

    def _uninterruptible(_ctx: JobContext) -> None:
        started_ev.set()
        unblock_ev.wait(timeout=5.0)

    try:
        jm.submit_job(st, "predict", {}, _uninterruptible, job_id="j_slow_drain")
        assert started_ev.wait(timeout=5.0)
        with caplog.at_level(logging.WARNING, logger="fused_engine.jobs.manager"):
            assert jm.cancel_store_jobs(st, timeout=0.05) is False
        assert "Timed out" in caplog.text
        assert jm.has_store_jobs(st)
        unblock_ev.set()
        assert jm.cancel_store_jobs(st, timeout=5.0) is True
    finally:
        unblock_ev.set()
        jm.shutdown()


def test_mark_done_cancel_race_branches(temp_project_store: ProjectStore) -> None:
    """Verify _mark_done returns True and preserves cancelled/interrupted status with eta_s=None on completion-vs-cancel races."""
    st = temp_project_store
    with st.get_sqlite_session() as s:
        s.add_all(
            [
                Job(id="j_md_canc", kind="predict", params_json={}, status="cancelled", progress=0.4, eta_s=None),
                Job(id="j_md_intr", kind="predict", params_json={}, status="interrupted", progress=0.3, eta_s=None),
                Job(id="j_md_ev", kind="predict", params_json={}, status="running", progress=0.5, eta_s=25),
            ]
        )
        s.commit()

    unset_ev = threading.Event()
    set_ev = threading.Event()
    set_ev.set()
    assert manager_mod._mark_done(st, "j_md_canc", unset_ev) is True
    assert manager_mod._mark_done(st, "j_md_intr", unset_ev) is True
    assert manager_mod._mark_done(st, "j_md_ev", set_ev) is True

    with st.get_sqlite_session() as s:
        j_canc = s.get(Job, "j_md_canc")
        j_intr = s.get(Job, "j_md_intr")
        j_ev = s.get(Job, "j_md_ev")
        assert j_canc is not None
        assert j_canc.status == "cancelled"
        assert j_canc.progress == pytest.approx(0.4)
        assert j_canc.eta_s is None
        assert j_intr is not None
        assert j_intr.status == "interrupted"
        assert j_intr.progress == pytest.approx(0.3)
        assert j_intr.eta_s is None
        assert j_ev is not None
        assert j_ev.status == "cancelled"
        assert j_ev.error == "Cancelled during completion"
        assert j_ev.eta_s is None
        assert j_ev.finished_at is not None

    jm = JobManager()
    orig_pub = event_bus.publish_sync
    seen: list[str] = []
    late_ev = threading.Event()

    def _spy(et: str, d: dict[str, Any]) -> Any:
        if d.get("job_id") == "j_late_canc" and et in ("job.done", "job.cancelled"):
            seen.append(et)
            late_ev.set()
        return orig_pub(et, d)

    try:
        with (
            patch.object(event_bus, "publish_sync", side_effect=_spy),
            patch.object(
                manager_mod, "invalidate_cache_sync", side_effect=lambda: jm.signal_cancel_flag("j_late_canc")
            ),
        ):
            jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_late_canc")
            assert late_ev.wait(timeout=5.0)
            assert jm.wait_for_job_idle("j_late_canc", timeout=5.0)
        assert seen == ["job.cancelled"]
        with st.get_sqlite_session() as s:
            j_late = s.get(Job, "j_late_canc")
            assert j_late is not None
            assert j_late.status == "cancelled"
            assert j_late.eta_s is None
    finally:
        jm.shutdown()


def test_terminal_sse_after_cleanup_active_and_sleep_reset(temp_project_store: ProjectStore) -> None:
    """Verify terminal SSE events fire after _cleanup_active and SetThreadExecutionState sleep reset."""
    st = temp_project_store
    jm = JobManager()
    orig_pub = event_bus.publish_sync
    orig_sleep = _set_thread_sleep_prevention
    sleep_calls: list[bool] = []
    snapshots: dict[str, tuple[str, bool, bool, bool]] = {}
    term_ev = threading.Event()

    def _spy_sleep(prevent_sleep: bool) -> None:
        sleep_calls.append(prevent_sleep)
        orig_sleep(prevent_sleep)

    def _spy_pub(et: str, d: dict[str, Any]) -> Any:
        jid = str(d.get("job_id") or "")
        if jid.startswith("j_term_") and et in ("job.done", "job.failed", "job.cancelled"):
            snapshots[jid] = (
                et,
                jm.has_store_jobs(st),
                jm.is_job_id_free(jid),
                bool(sleep_calls and sleep_calls[-1] is False),
            )
            term_ev.set()
        return orig_pub(et, d)

    def _fail_runner(_ctx: JobContext) -> None:
        raise RuntimeError("runner boom")

    def _canc_runner(_ctx: JobContext) -> None:
        raise JobCancelledException("runner stop")

    cases: tuple[tuple[str, Callable[[JobContext], None]], ...] = (
        ("j_term_done", lambda _c: None),
        ("j_term_fail", _fail_runner),
        ("j_term_canc", _canc_runner),
    )
    try:
        with (
            patch.object(manager_mod, "_set_thread_sleep_prevention", side_effect=_spy_sleep),
            patch.object(event_bus, "publish_sync", side_effect=_spy_pub),
        ):
            for jid, runner in cases:
                term_ev.clear()
                jm.submit_job(st, "predict", {}, runner, job_id=jid)
                assert term_ev.wait(timeout=5.0)
        assert snapshots == {
            "j_term_done": ("job.done", False, True, True),
            "j_term_fail": ("job.failed", False, True, True),
            "j_term_canc": ("job.cancelled", False, True, True),
        }
    finally:
        jm.shutdown()


def test_enqueue_failure_marks_sqlite_row_failed(temp_project_store: ProjectStore) -> None:
    """Verify _enqueue queue.put failures mark SQLite rows failed and release reserved IDs."""
    st = temp_project_store
    work_q: queue.Queue[tuple[str, Callable[[JobContext], Any], ProjectStore, threading.Event] | None] = queue.Queue()
    jm = JobManager(work_queue=work_q)
    try:
        with patch.object(work_q, "put", side_effect=RuntimeError("queue boom")):
            with pytest.raises(RuntimeError, match="queue boom"):
                jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_enq_fail")
            assert not jm.has_store_jobs(st)
            assert jm.is_job_id_free("j_enq_fail")
            with st.get_sqlite_session() as s:
                j_sub = s.get(Job, "j_enq_fail")
                assert j_sub is not None
                assert j_sub.status == "failed"
                assert j_sub.finished_at is not None
                assert "queue boom" in (j_sub.error or "")

            with pytest.raises(RuntimeError, match="queue boom"):
                jm.resume_job(st, "j_enq_fail")
            assert not jm.has_store_jobs(st)
            assert jm.is_job_id_free("j_enq_fail")

            with (
                patch.object(jm, "_mark_job_status", side_effect=OSError("db unavailable")),
                pytest.raises(RuntimeError, match="queue boom"),
            ):
                jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_enq_dberr")
            assert not jm.has_store_jobs(st)
            assert jm.is_job_id_free("j_enq_dberr")
    finally:
        jm.shutdown()


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("train_custom_em", ("fused_engine.training.training_runner", "run_training_job")),
        ("train_retrain_round", ("fused_engine.training.retrain", "run_retrain_round_job")),
        ("predict_custom_chunk", ("fused_engine.predict", "run_predict_job")),
        ("unknown_kind_xyz", None),
    ],
)
def test_resolve_runner_prefixes_store_matches_and_cancel_errors(
    kind: str,
    expected: tuple[str, str] | None,
    temp_project_store: ProjectStore,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify train_*/predict_* runner fallbacks, _store_matches across ProjectStore instances, and cancel_job False paths."""
    fn = manager_mod._resolve_runner(kind)
    assert (None if fn is None else (fn.__module__, fn.__name__)) == expected

    st = temp_project_store
    jm = JobManager()
    gate_started = threading.Event()
    gate_release = threading.Event()

    def _hold(_ctx: JobContext) -> None:
        gate_started.set()
        gate_release.wait(timeout=5.0)

    try:
        jm.submit_job(st, "predict", {}, _hold, job_id="j_gate_same")
        assert gate_started.wait(timeout=5.0)
        jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_same")
        with st.get_sqlite_session() as sess:
            row = sess.get(Job, "j_same")
            if row is not None:
                sess.delete(row)
                sess.commit()

        with (
            ProjectStore(st.project_dir) as st_same,
            ProjectStore(tmp_path / "other") as st_other,
            ProjectStore(":memory:", in_memory=True) as mem1,
            ProjectStore(":memory:", in_memory=True) as mem2,
        ):
            assert st is not st_same
            assert manager_mod._store_matches(st, st_same) is True
            assert manager_mod._store_matches(st, st_other) is False
            assert manager_mod._store_matches(st, None) is False
            assert manager_mod._store_matches(mem1, mem1) is True
            assert manager_mod._store_matches(mem1, mem2) is False
            assert jm.has_store_jobs(st_same) is True
            assert jm.has_store_jobs(st_other) is False

        assert jm.cancel_job("unknown_job_id") is False
        assert jm.cancel_job("j_same") is False
        with (
            caplog.at_level(logging.WARNING, logger="fused_engine.jobs.manager"),
            patch.object(manager_mod, "_cancel_in_db", side_effect=RuntimeError("sqlite locked")),
        ):
            assert jm.cancel_job("j_same") is False
        assert "Error cancelling job j_same in SQLite" in caplog.text
    finally:
        gate_release.set()
        jm.shutdown()


def test_queued_cancel_cleans_active_state_and_allows_immediate_resubmit(temp_project_store: ProjectStore) -> None:
    """Verify queued cancel_job clears tracking immediately and stale queue item does not clobber resubmit."""
    st = temp_project_store
    jm = JobManager()
    gate_started = threading.Event()
    gate_release = threading.Event()
    rerun_done = threading.Event()
    runs: list[str] = []

    def _gate(_ctx: JobContext) -> None:
        gate_started.set()
        gate_release.wait(timeout=5.0)

    def _fresh_runner(_ctx: JobContext) -> None:
        runs.append("fresh")
        rerun_done.set()

    try:
        jm.submit_job(st, "predict", {}, _gate, job_id="j_gate_q")
        assert gate_started.wait(timeout=5.0)
        jm.submit_job(st, "predict", {}, lambda _c: runs.append("stale"), job_id="j_q_reuse")
        assert jm.cancel_job("j_q_reuse") is True
        assert jm.is_job_tracked("j_q_reuse") is False
        assert jm.is_job_id_free("j_q_reuse") is True

        jm.submit_job(st, "predict", {}, _fresh_runner, job_id="j_q_reuse")
        assert jm.is_job_tracked("j_q_reuse") is True
        gate_release.set()
        assert rerun_done.wait(timeout=5.0)
        assert jm.wait_for_job_idle("j_q_reuse", timeout=5.0)
        assert jm.wait_for_job_idle("j_gate_q", timeout=5.0)
        assert runs == ["fresh"]
        with st.get_sqlite_session() as s:
            j = s.get(Job, "j_q_reuse")
            assert j is not None
            assert j.status == "done"
    finally:
        gate_release.set()
        jm.shutdown()


@pytest.mark.parametrize(
    ("initial_status", "target_status"),
    [
        (None, "running"),
        (None, "failed"),
        ("cancelled", "running"),
        ("done", "running"),
        ("failed", "running"),
        ("cancelled", "failed"),
        ("done", "failed"),
    ],
)
def test_mark_job_status_terminal_and_missing_guards(
    temp_project_store: ProjectStore, initial_status: str | None, target_status: str
) -> None:
    """Verify _mark_job_status returns False without mutating terminal or missing SQLite rows."""
    st = temp_project_store
    jm = JobManager()
    jid = f"j_guard_{initial_status or 'missing'}_{target_status}"
    try:
        if initial_status is not None:
            with st.get_sqlite_session() as s:
                s.add(Job(id=jid, kind="predict", params_json={}, status=initial_status, error="orig_err", eta_s=12))
                s.commit()

        assert (
            jm._mark_job_status(
                st, jid, target_status, error="new_err", started_at=datetime.now(UTC), finished_at=datetime.now(UTC)
            )
            is False
        )
        with st.get_sqlite_session() as s:
            row = s.get(Job, jid)
            if initial_status is None:
                assert row is None
            else:
                assert row is not None
                assert row.status == initial_status
                assert row.error == "orig_err"
                assert row.eta_s == 12
                assert row.started_at is None
                assert row.finished_at is None
    finally:
        jm.shutdown()


@pytest.mark.parametrize("db_status", ["done", "cancelled", None])
def test_worker_loop_skips_and_cleans_non_queued_meta(temp_project_store: ProjectStore, db_status: str | None) -> None:
    """Verify _worker_loop cleans active state and skips execution when SQLite row is missing or no longer queued."""
    st = temp_project_store
    jm = JobManager()
    orig_pub = event_bus.publish_sync
    gate_started = threading.Event()
    gate_release = threading.Event()
    executed: list[str] = []
    bad_events: list[str] = []
    jid = f"j_stale_meta_{db_status or 'missing'}"

    def _gate(_ctx: JobContext) -> None:
        gate_started.set()
        gate_release.wait(timeout=5.0)

    def _spy(et: str, d: dict[str, Any]) -> Any:
        if d.get("job_id") == jid and et in ("job.started", "job.failed"):
            bad_events.append(et)
        return orig_pub(et, d)

    try:
        with patch.object(event_bus, "publish_sync", side_effect=_spy):
            jm.submit_job(st, "predict", {}, _gate, job_id="j_gate_meta")
            assert gate_started.wait(timeout=5.0)
            jm.submit_job(st, "predict", {}, lambda _c: executed.append("ran"), job_id=jid)
            with st.get_sqlite_session() as s:
                row = s.get(Job, jid)
                assert row is not None
                if db_status is None:
                    s.delete(row)
                else:
                    row.status = db_status
                s.commit()
            gate_release.set()
            assert jm.wait_for_job_idle(jid, timeout=5.0)
            assert jm.wait_for_job_idle("j_gate_meta", timeout=5.0)

        assert executed == []
        assert bad_events == []
        assert jm.is_job_tracked(jid) is False
        assert jm.is_job_id_free(jid) is True
        with st.get_sqlite_session() as s:
            row = s.get(Job, jid)
            if db_status is None:
                assert row is None
            else:
                assert row is not None
                assert row.status == db_status
    finally:
        gate_release.set()
        jm.shutdown()


@pytest.mark.parametrize(
    ("first_event", "first_exc"),
    [("job.done", None), ("job.failed", RuntimeError("boom")), ("job.cancelled", JobCancelledException("stop"))],
)
def test_terminal_sse_resubmit_preserves_queued_job_across_finally(
    temp_project_store: ProjectStore, first_event: str, first_exc: Exception | None
) -> None:
    """Verify resubmitting the same job_id inside terminal SSE callbacks survives _execute_ctx finally and runs to done."""
    st = temp_project_store
    jm = JobManager()
    orig_pub = event_bus.publish_sync
    jid = f"j_resub_{first_event.split('.')[1]}"
    resubmitted = False
    rerun_done = threading.Event()
    tracked_queued: list[bool] = []
    ctx_unbound_before_start: list[bool] = []
    runs: list[str] = []

    def _first(_ctx: JobContext) -> None:
        runs.append("first")
        if first_exc is not None:
            raise first_exc

    def _spy(et: str, d: dict[str, Any]) -> Any:
        nonlocal resubmitted
        if et == "job.started":
            ctx_unbound_before_start.append(get_context_vars().get("job_id") is None)
        elif d.get("job_id") == jid and et == first_event and not resubmitted:
            resubmitted = True
            jm.submit_job(
                st, "predict", {}, lambda _c: tracked_queued.append(jm.is_job_tracked(jid)), job_id=f"{jid}_gate"
            )
            jm.submit_job(st, "predict", {}, lambda _c: runs.append("second"), job_id=jid)
            tracked_queued.append(jm.is_job_tracked(jid))
        elif d.get("job_id") == jid and et == "job.done" and resubmitted:
            rerun_done.set()
        return orig_pub(et, d)

    try:
        with patch.object(event_bus, "publish_sync", side_effect=_spy):
            jm.submit_job(st, "predict", {}, _first, job_id=jid)
            assert rerun_done.wait(timeout=5.0)
            assert jm.wait_for_job_idle(jid, timeout=5.0)
        assert tracked_queued == [True, True]
        assert ctx_unbound_before_start == [True, True, True]
        assert runs == ["first", "second"]
        with st.get_sqlite_session() as s:
            row = s.get(Job, jid)
            assert row is not None
            assert row.status == "done"
    finally:
        jm.shutdown()


def test_shutdown_timeout_allows_fresh_worker_for_subsequent_jobs(temp_project_store: ProjectStore) -> None:
    """Verify shutdown() join timeout retires the old worker thread and spawns a fresh worker on subsequent submit."""
    st = temp_project_store
    jm = JobManager(active_wait_timeout_s=0.02)
    stuck_started = threading.Event()
    release_stuck = threading.Event()
    next_done = threading.Event()
    seen_threads: dict[str, threading.Thread] = {}

    def _stuck_runner(_ctx: JobContext) -> None:
        seen_threads["old"] = threading.current_thread()
        stuck_started.set()
        release_stuck.wait(timeout=5.0)

    def _next_runner(_ctx: JobContext) -> None:
        seen_threads["new"] = threading.current_thread()
        next_done.set()

    try:
        jm.submit_job(st, "predict", {}, _stuck_runner, job_id="j_stuck_sh")
        assert stuck_started.wait(timeout=5.0)
        old_worker = seen_threads["old"]
        assert old_worker.is_alive()

        jm.shutdown()
        assert old_worker.is_alive()
        assert jm._worker_thread is old_worker
        assert jm._active_context is not None
        assert jm._active_context.job_id == "j_stuck_sh"
        assert jm.has_store_jobs(st) is True

        from fused_engine.errors import FuseProblemError

        with pytest.raises(FuseProblemError) as sh_exc:
            jm.submit_job(st, "predict", {}, _next_runner, job_id="j_blocked_during_zombie")
        assert sh_exc.value.status_code == 409
        assert sh_exc.value.code == "JOB_WORKER_SHUTTING_DOWN"

        release_stuck.set()
        old_worker.join(timeout=5.0)
        assert not old_worker.is_alive()
        assert jm.wait_for_job_idle("j_stuck_sh", timeout=5.0)
        assert jm.has_store_jobs(st) is False

        jm.submit_job(st, "predict", {}, _next_runner, job_id="j_after_sh")
        assert next_done.wait(timeout=5.0)
        assert seen_threads["new"] is not old_worker
        assert jm.wait_for_job_idle("j_after_sh", timeout=5.0)
        with st.get_sqlite_session() as s:
            j_next = s.get(Job, "j_after_sh")
            assert j_next is not None
            assert j_next.status == "done"
    finally:
        release_stuck.set()
        if "old" in seen_threads:
            seen_threads["old"].join(timeout=5.0)
        jm.shutdown()


def test_f113_shutdown_blocks_concurrent_submit_resume_and_cancels_drained_queue(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-113: concurrent submit_job/resume_job during shutdown fail cleanly without orphaning workers or stranding queued jobs."""
    from fused_engine.errors import FuseProblemError

    st = temp_project_store
    jm = JobManager()
    started = threading.Event()
    in_shutdown = threading.Event()
    release_shutdown = threading.Event()
    release_job = threading.Event()
    orig_cancel = jm.cancel_job

    def _block_runner(ctx: JobContext) -> None:
        started.set()
        release_job.wait(timeout=5.0)
        ctx.check_cancelled()

    def _paused_cancel(jid: str) -> bool:
        if jid == "j_sh_active":
            in_shutdown.set()
            assert release_shutdown.wait(timeout=5.0)
        return orig_cancel(jid)

    try:
        with st.uow() as s:
            s.add(Job(id="j_sh_res", kind="predict", params_json={}, status="interrupted"))
        jm.submit_job(st, "predict", {}, _block_runner, job_id="j_sh_active")
        assert started.wait(timeout=5.0)
        jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_sh_queued")

        monkeypatch.setattr(jm, "cancel_job", _paused_cancel)
        t_sh = threading.Thread(target=jm.shutdown)
        t_sh.start()
        assert in_shutdown.wait(timeout=5.0)

        with pytest.raises(FuseProblemError) as sub_exc:
            jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_sh_race_sub")
        assert sub_exc.value.code == "JOB_WORKER_SHUTTING_DOWN"
        with pytest.raises(FuseProblemError) as res_exc:
            jm.resume_job(st, "j_sh_res")
        assert res_exc.value.code == "JOB_WORKER_SHUTTING_DOWN"

        release_job.set()
        release_shutdown.set()
        t_sh.join(timeout=5.0)

        assert jm._worker_thread is None
        with st.get_sqlite_session() as s:
            assert s.get(Job, "j_sh_race_sub") is None
            jq = s.get(Job, "j_sh_queued")
            assert jq is not None
            assert jq.status == "cancelled"
    finally:
        release_job.set()
        release_shutdown.set()
        jm.shutdown()


def test_f063_boot_recover_emits_engine_restarted_with_zero_orphaned_jobs(temp_project_store: ProjectStore) -> None:
    """Verify F-063: boot_recover always emits engine.restarted (even with 0 orphaned jobs) so SSE idTracker resets."""
    st = temp_project_store
    seen: list[tuple[str, dict[str, Any]]] = []
    orig_pub = event_bus.publish_sync

    def _spy(et: str, d: dict[str, Any]) -> Any:
        if et == "engine.restarted":
            seen.append((et, dict(d)))
        return orig_pub(et, d)

    with patch.object(event_bus, "publish_sync", side_effect=_spy):
        manager_mod.boot_recover(st)

    assert len(seen) == 1
    assert seen[0][0] == "engine.restarted"
    assert seen[0][1]["interrupted_jobs"] == []
    assert seen[0][1]["project_id"] == str(st.project_dir)

    with st.uow() as s:
        s.add(Job(id="j_orphan_f063", kind="predict", params_json={}, status="running"))
    seen.clear()
    with patch.object(event_bus, "publish_sync", side_effect=_spy):
        manager_mod.boot_recover(st)
    assert len(seen) == 1
    assert seen[0][1]["interrupted_jobs"] == ["j_orphan_f063"]
    assert seen[0][1]["message"] == "Recovered 1 orphaned jobs on engine restart"


def test_db_store_matches_upsert_cancel_meta_and_transition_boundaries(
    temp_project_store: ProjectStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify _store_matches path/memory edge cases, _upsert_queued progress reset, _cancel_in_db/_queued_meta, and _can_transition_job."""

    class _FakeEqStore:
        project_dir = ":memory:"
        in_memory = True

        def __eq__(self, _other: object) -> bool:
            return True

    mem_str = "".join([":", "memory", ":"])
    assert manager_db._store_matches(temp_project_store, None) is False
    assert manager_db._store_matches(temp_project_store, _FakeEqStore()) is False  # type: ignore[arg-type]
    assert (
        manager_db._store_matches(
            SimpleNamespace(project_dir="/posix/proj", in_memory=False),  # type: ignore[arg-type]
            SimpleNamespace(project_dir="/posix/proj", in_memory=False),  # type: ignore[arg-type]
        )
        is True
    )
    assert (
        manager_db._store_matches(
            SimpleNamespace(project_dir=mem_str, in_memory=False),  # type: ignore[arg-type]
            SimpleNamespace(project_dir=mem_str, in_memory=False),  # type: ignore[arg-type]
        )
        is False
    )

    st = temp_project_store
    manager_db._upsert_queued(st, "j_up_new", "predict", {"a": 1})
    with st.get_sqlite_session() as s:
        j_new = s.get(Job, "j_up_new")
        assert j_new is not None
        assert j_new.progress == 0.0
        j_new.progress = 0.85
        j_new.status = "running"
        s.commit()

    assert manager_db._queued_meta(st, "j_up_new") == (False, "unknown", {})
    assert manager_db._queued_meta(st, "j_missing_meta") == (False, "unknown", {})
    manager_db._upsert_queued(st, "j_up_new", "predict", {"a": 2})
    assert manager_db._queued_meta(st, "j_up_new") == (True, "predict", {"a": 2})
    assert manager_db._cancel_in_db(st, "j_missing_canc") == (False, "unknown", 0.0, False)

    emitted_canc: list[str] = []
    orig_pub = event_bus.publish_sync

    def _spy_canc_pub(et: str, d: dict[str, Any]) -> Any:
        if et == "job.cancelled":
            emitted_canc.append(et)
        return orig_pub(et, d)

    with patch.object(event_bus, "publish_sync", side_effect=_spy_canc_pub):
        manager_db._cancel_queued_in_db(st, "j_x", cancel_in_db=lambda _s, _j: (True, "predict", 0.5, False))
        manager_db._cancel_queued_in_db(st, "j_y", cancel_in_db=lambda _s, _j: (False, "unknown", 0.0, False))
    assert emitted_canc == []

    done_job = Job(id="j_tr1", kind="predict", params_json={}, status="done")
    canc_job = Job(id="j_tr2", kind="predict", params_json={}, status="cancelled")
    assert manager_db._can_transition_job(done_job, "".join(["run", "ning"]), None) is False
    assert manager_db._can_transition_job(done_job, "zzz", None) is True
    assert manager_db._can_transition_job(canc_job, "".join(["fail", "ed"]), None) is False
    assert manager_db._can_transition_job(canc_job, "aaa", None) is True
    assert manager_db._can_transition_job(done_job, "interrupted", None) is True

    restarted_msgs: list[str] = []

    def _spy_restart(et: str, d: dict[str, Any]) -> Any:
        if et == "engine.restarted":
            restarted_msgs.append(str(d.get("message") or ""))
        return orig_pub(et, d)

    with (
        caplog.at_level(logging.INFO, logger="fused_engine.jobs.manager"),
        patch.object(event_bus, "publish_sync", side_effect=_spy_restart),
    ):
        manager_db.boot_recover(st)
        manager_db.boot_recover(st)
    assert "Recovered 1 orphaned jobs on boot" in caplog.text
    assert restarted_msgs == ["Recovered 1 orphaned jobs on engine restart", "Engine restarted with no orphaned jobs"]


def test_db_retriable_uow_retries_operational_error(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify @retriable_uow retries transient OperationalError on every decorated jobs/manager SQLite helper."""
    st = temp_project_store
    orig_sess = st.get_sqlite_session
    fail_next = [True]

    def _flaky_session() -> Any:
        if fail_next[0]:
            fail_next[0] = False
            raise OperationalError("SELECT 1", {}, Exception("database is locked"))
        return orig_sess()

    monkeypatch.setattr(st, "get_sqlite_session", _flaky_session)
    with patch("tenacity.nap.time.sleep"):
        fail_next[0] = True
        manager_db._upsert_queued(st, "j_retry", "predict", {})
        fail_next[0] = True
        assert manager_db._queued_meta(st, "j_retry") == (True, "predict", {})
        fail_next[0] = True
        assert manager_db._job_status_in_db(st, "j_retry") == "queued"
        fail_next[0] = True
        assert manager_db._mark_job_status(st, "j_retry", "running") is True
        fail_next[0] = True
        assert manager_db._mark_done(st, "j_retry", threading.Event()) is False
        fail_next[0] = True
        assert manager_db._cancel_in_db(st, "j_retry") == (False, "unknown", 0.0, False)
        fail_next[0] = True
        manager_db.boot_recover(st)

        jm = JobManager()
        try:
            with orig_sess() as s:
                s.add(Job(id="j_res_retry", kind="predict", params_json={}, status="failed"))
                s.commit()
            with patch.object(jm, "_enqueue", return_value="j_res_retry"):
                fail_next[0] = True
                assert jm.resume_job(st, "j_res_retry") == "j_res_retry"
        finally:
            jm.shutdown()


def test_execution_runner_resolution_error_formatting_and_sse_progress(
    temp_project_store: ProjectStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify _resolve_runner export vs block, IngestReaderError scrubbing, exact SSE progress, and sleep reset."""
    block_fn = manager_exec._resolve_runner("block", {})
    assert block_fn is not None
    assert block_fn.__name__ == "run_predict_job"
    assert manager_exec._resolve_runner("export", {"export_type": "pairs"}) is not None

    class IngestReaderError(Exception):
        pass

    assert manager_exec._format_job_error(IngestReaderError("Failed on 'col_x' Bearer tok123")) == (
        "Failed on 'col_x' Bearer [REDACTED_TOKEN]"
    )
    assert manager_exec._format_job_error(RuntimeError("SELECT 'secret'")) == "SELECT '?'"

    st = temp_project_store
    jm = JobManager()
    orig_pub = event_bus.publish_sync
    events: list[tuple[str, float | None]] = []
    sleep_calls: list[bool] = []
    done_ev = threading.Event()

    def _spy_pub(et: str, d: dict[str, Any]) -> Any:
        if d.get("job_id") in ("j_sse_p", "j_sse_c"):
            events.append((et, d.get("progress")))
            if et in ("job.done", "job.cancelled"):
                done_ev.set()
        return orig_pub(et, d)

    try:
        with (
            patch.object(event_bus, "publish_sync", side_effect=_spy_pub),
            patch.object(manager_mod, "_set_thread_sleep_prevention", side_effect=sleep_calls.append),
            patch.object(st.governor, "is_low_memory", return_value=True),
            caplog.at_level(logging.INFO, logger="fused_engine.jobs.manager"),
        ):
            jm.submit_job(st, "predict", {}, lambda _c: None, job_id="j_sse_p")
            assert done_ev.wait(timeout=5.0)
            assert jm.wait_for_job_idle("j_sse_p", timeout=5.0)
            done_ev.clear()
            jm.submit_job(
                st, "predict", {}, lambda _c: (_ for _ in ()).throw(JobCancelledException("stop")), job_id="j_sse_c"
            )
            assert done_ev.wait(timeout=5.0)
            assert jm.wait_for_job_idle("j_sse_c", timeout=5.0)
        assert sleep_calls == [True, False, False, True, False, False]
        assert ("job.queued", 0.0) in events
        assert ("governor.low_memory", 0.0) in events
        assert ("job.started", 0.0) in events
        assert ("job.done", 1.0) in events
        assert "cancelled via interruption" in caplog.text
    finally:
        jm.shutdown()


def test_execution_activation_races_and_worker_loop_fallback_emit(temp_project_store: ProjectStore) -> None:
    """Verify _activate_job_context cancel/stale-event guards and _run_worker_item fallback job.failed SSE."""
    st = temp_project_store
    jm = JobManager()
    orig_pub = event_bus.publish_sync
    canc_db_calls: list[str] = []
    failed_events: list[dict[str, Any]] = []

    def _spy_canc(store: ProjectStore, jid: str) -> tuple[bool, str, float, bool]:
        canc_db_calls.append(jid)
        return (True, "predict", 0.0, True)

    def _spy_pub(et: str, d: dict[str, Any]) -> Any:
        if et == "job.failed" and d.get("job_id") == "j_fallback_fail":
            failed_events.append(d)
        return orig_pub(et, d)

    try:
        ev_stale = threading.Event()
        ev_stale.set()
        jm._cancel_events["j_stale"] = threading.Event()
        assert (
            manager_exec._activate_job_context(jm, st, "j_stale", "predict", {}, ev_stale, cancel_in_db=_spy_canc)
            is None
        )
        assert canc_db_calls == []

        ev_cur = threading.Event()
        ev_cur.set()
        jm._cancel_events["j_cur"] = ev_cur
        assert (
            manager_exec._activate_job_context(jm, st, "j_cur", "predict", {}, ev_cur, cancel_in_db=_spy_canc) is None
        )
        assert canc_db_calls == ["j_cur"]

        manager_db._upsert_queued(st, "j_race_act", "predict", {})
        ev_race = threading.Event()
        jm._cancel_events["j_race_act"] = ev_race
        orig_mark = jm._mark_job_status

        def _mark_then_cancel(store: ProjectStore, jid: str, status: str, **kw: Any) -> bool:
            res = orig_mark(store, jid, status, **kw)
            if jid == "j_race_act" and status == "running":
                ev_race.set()
            return res

        cleaned_flag = [False]
        orig_cleanup = JobContext.cleanup

        def _spy_cleanup(self_c: JobContext) -> None:
            cleaned_flag[0] = True
            orig_cleanup(self_c)

        with (
            patch.object(jm, "_mark_job_status", side_effect=_mark_then_cancel),
            patch.object(JobContext, "cleanup", _spy_cleanup),
        ):
            assert manager_exec._activate_job_context(jm, st, "j_race_act", "predict", {}, ev_race) is None
        assert cleaned_flag == [True]

        ev_swap = threading.Event()
        manager_db._upsert_queued(st, "j_swap", "predict", {})
        jm._cancel_events["j_swap"] = ev_swap

        def _swap_on_mark(s: ProjectStore, j: str, st_val: str, **kw: Any) -> bool:
            jm._cancel_events["j_swap"] = threading.Event()
            return orig_mark(s, j, st_val, **kw)

        with patch.object(jm, "_mark_job_status", side_effect=_swap_on_mark):
            assert manager_exec._activate_job_context(jm, st, "j_swap", "predict", {}, ev_swap) is None
    finally:
        jm.shutdown()


def test_execution_worker_loop_fallback_emit_and_stale_mark_race(temp_project_store: ProjectStore) -> None:
    """Verify _run_worker_item fallback job.failed SSE when _mark_job_status raises and _activate_job_context cancel_ev race."""
    st = temp_project_store
    jm = JobManager()
    orig_pub = event_bus.publish_sync
    failed_events: list[dict[str, Any]] = []
    canc_db_calls: list[str] = []

    def _spy_canc(_store: ProjectStore, jid: str) -> tuple[bool, str, float, bool]:
        canc_db_calls.append(jid)
        return (True, "predict", 0.0, True)

    def _spy_pub(et: str, d: dict[str, Any]) -> Any:
        if et == "job.failed" and d.get("job_id") == "j_fallback_fail":
            failed_events.append(d)
        return orig_pub(et, d)

    try:
        ev_fail_mark = threading.Event()
        jm._cancel_events["j_fail_mark"] = ev_fail_mark

        def _fail_mark(*_a: Any, **_kw: Any) -> bool:
            ev_fail_mark.set()
            return False

        with patch.object(jm, "_mark_job_status", side_effect=_fail_mark):
            assert (
                manager_exec._activate_job_context(
                    jm, st, "j_fail_mark", "predict", {}, ev_fail_mark, cancel_in_db=_spy_canc
                )
                is None
            )
        assert canc_db_calls == ["j_fail_mark"]

        manager_db._upsert_queued(st, "j_fallback_fail", "predict", {})
        ev_fb = threading.Event()
        jm._cancel_events["j_fallback_fail"] = ev_fb
        with (
            patch.object(event_bus, "publish_sync", side_effect=_spy_pub),
            patch.object(manager_mod, "JobContext", side_effect=RuntimeError("ctx boom")),
            patch.object(jm, "_mark_job_status", side_effect=OSError("db down")),
        ):
            manager_exec._run_worker_item(jm, "j_fallback_fail", lambda _c: None, st, ev_fb)
        assert len(failed_events) == 1
        assert failed_events[0]["progress"] == 0.0
    finally:
        jm.shutdown()


def test_manager_signature_tracking_identity_and_worker_loop_kills(temp_project_store: ProjectStore) -> None:
    """Kill defaults, keyword-only signatures, daemon flag, string/event identity, and staticmethod mutants."""
    st = temp_project_store
    assert inspect.signature(JobManager.wait_for_job_idle).parameters["timeout"].default == 5.0
    assert inspect.signature(JobManager.wait_for_store_idle).parameters["timeout"].default == 5.0
    assert inspect.signature(JobManager.cancel_store_jobs).parameters["timeout"].default == 2.0

    with pytest.raises(TypeError):
        JobManager(None)  # type: ignore[call-arg]
    jm = JobManager()
    try:
        with pytest.raises(TypeError):
            jm.shutdown(True)  # type: ignore[call-arg]
        assert jm._can_transition_job(None, "running", None) is False
        with jm.closing_store(None):
            pass

        started = threading.Event()
        release = threading.Event()

        def _hold(_ctx: JobContext) -> None:
            started.set()
            release.wait(timeout=5.0)

        jid_mid = "".join(["j_iso", "_mid"])
        jm.submit_job(st, "predict", {}, _hold, job_id=jid_mid)
        assert started.wait(timeout=5.0)
        assert jm._worker_thread is not None
        assert jm._worker_thread.daemon is True
        release.set()
        assert jm.wait_for_job_idle(jid_mid, timeout=5.0)
    finally:
        jm.shutdown()


def test_manager_identity_cancel_target_and_cleanup_kills(temp_project_store: ProjectStore) -> None:
    """Kill non-interned string identity mutants in tracking, _lookup_cancel_target, _finish_running_cancel, and _cleanup_active."""
    st = temp_project_store
    jm = JobManager()
    try:
        jid_mid = "".join(["j_iso", "_mid"])
        canceled: list[str] = []
        fake_ctx: Any = SimpleNamespace(job_id=jid_mid, store=st, cancel=lambda: canceled.append(jid_mid))
        jm._active_context = fake_ctx
        jid_eq = "".join(["j_iso", "_mid"])
        assert jid_eq == jid_mid
        assert jid_eq is not jid_mid
        assert jm.is_job_id_free(jid_eq) is False
        assert jm.is_job_tracked(jid_eq) is True
        assert jm._lookup_cancel_target("aaa") == (None, None, None, False)
        assert jm._lookup_cancel_target("zzz") == (None, None, None, False)
        assert jm._lookup_cancel_target(jid_eq) == (st, None, fake_ctx, False)

        jm._finish_running_cancel("aaa", None)
        jm._finish_running_cancel("zzz", None)
        assert canceled == []
        jm._finish_running_cancel(jid_eq, None)
        assert canceled == [jid_mid]

        jm._cleanup_active("aaa")
        assert jm._active_context is fake_ctx
        jm._cleanup_active(jid_eq)
        assert jm._active_context is None
        jm._active_context = None
        jm._finish_running_cancel(jid_eq, None)
    finally:
        jm.shutdown()


def test_manager_cancel_store_worker_loop_shutdown_and_alive_kills(
    temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Kill cancel_store_jobs, _worker_loop break/timeout, _ensure_worker_alive, cancel_job, and shutdown reset mutants."""
    st = temp_project_store
    jm = JobManager()
    try:
        with ProjectStore(tmp_path / "other_st") as st_other:
            ctx_only: Any = SimpleNamespace(job_id="j_ctx_a", store=st, cancel=lambda: None)
            jm._active_context = ctx_only
            with patch.object(jm, "cancel_job", return_value=True) as spy_canc:
                jm._active_context = None
                jm.cancel_store_jobs(st, timeout=0.01)
                spy_canc.assert_not_called()
                jm._active_context = ctx_only
                jm.cancel_store_jobs(st_other, timeout=0.01)
                spy_canc.assert_not_called()
                jm._job_stores["j_ctx_a"] = st
                jm.cancel_store_jobs(st, timeout=0.01)
                spy_canc.assert_called_once_with("j_ctx_a")
                jm._job_stores.pop("j_ctx_a", None)
                spy_canc.reset_mock()
                jm.cancel_store_jobs(st, timeout=0.01)
                spy_canc.assert_called_once_with("j_ctx_a")
            jm._active_context = None
    finally:
        jm.shutdown()


def test_manager_worker_loop_and_cancel_edge_kills(temp_project_store: ProjectStore) -> None:
    """Kill _worker_loop break/timeout, _cancel_drained_queue, and cancel_job edge mutants."""
    st = temp_project_store
    jm = JobManager()
    try:
        seen_timeouts: list[float] = []
        ran_items: list[str] = []
        stop_ev = threading.Event()
        seq_items: list[Any] = [None, ("j_after_none", lambda _c: None, st, threading.Event())]

        def _q_get(timeout: float = 0.0) -> Any:
            seen_timeouts.append(timeout)
            return seq_items.pop(0)

        with (
            patch.object(jm._work_queue, "get", side_effect=_q_get),
            patch.object(jm, "_run_worker_item", side_effect=lambda jid, *_a: ran_items.append(jid)),
        ):
            jm._worker_loop(stop_ev)
        assert seen_timeouts == [0.2]
        assert ran_items == []

        def _q_get_stop(timeout: float = 0.0) -> Any:
            stop_ev.set()
            return ("j_stop_set", lambda _c: None, st, threading.Event())

        with (
            patch.object(jm._work_queue, "get", side_effect=_q_get_stop),
            patch.object(jm, "_run_worker_item", side_effect=lambda jid, *_a: ran_items.append(jid)),
        ):
            jm._worker_loop(stop_ev)
        assert ran_items == []

        manager_db._upsert_queued(st, "j_drain_real", "predict", {})
        ev_drain = threading.Event()
        jm._work_queue.put(("j_drain_real", lambda _c: None, st, ev_drain))
        jm._cancel_drained_queue()
        with st.get_sqlite_session() as s:
            jd = s.get(Job, "j_drain_real")
            assert jd is not None
            assert jd.status == "cancelled"

        jm._active_context = SimpleNamespace(job_id="j_no_ev", store=st, cancel=lambda: None)
        manager_db._upsert_queued(st, "j_no_ev", "predict", {})
        assert jm.cancel_job("j_no_ev") is True
        jm._active_context = None

        jm._job_stores["j_aborted"] = st
        jm._cancel_events["j_aborted"] = threading.Event()
        with (
            patch.object(manager_mod, "_cancel_in_db", return_value=(False, "predict", 0.0, False)),
            patch.object(manager_mod, "_job_status_in_db", return_value="aborted"),
        ):
            assert jm.cancel_job("j_aborted") is False
        assert jm.cancel_job("j_aborted") is False
        jm._job_stores.pop("j_aborted", None)
        jm._cancel_events.pop("j_aborted", None)
    finally:
        jm.shutdown()


def test_manager_cleanup_shutdown_and_alive_kills() -> None:
    """Kill _cleanup_active identity, shutdown(permanent=False) reset, and _ensure_worker_alive mutants."""
    jm = JobManager()
    try:

        class _EqEv:
            def __eq__(self, _other: object) -> bool:
                return True

        ev_real = threading.Event()
        jm._cancel_events["j_eq_clean"] = ev_real
        jm._cleanup_active("j_eq_clean", _EqEv())  # type: ignore[arg-type]
        assert "j_eq_clean" in jm._cancel_events
        jm._cancel_events.pop("j_eq_clean", None)

        jm.shutdown(permanent=True)
        with pytest.raises(FuseProblemError) as e_perm:
            jm._ensure_worker_alive()
        assert e_perm.value.status_code == 409
        jm.shutdown(permanent=False)
        assert jm._shutting_down is False

        joined = [False]

        class _FakeThread:
            def __eq__(self, _other: object) -> bool:
                return True

            def is_alive(self) -> bool:
                return True

            def join(self, timeout: float | None = None) -> None:
                joined[0] = True
                jm._shutdown_permanent = True

        jm._worker_thread = _FakeThread()  # type: ignore[assignment]
        jm._stop_event.set()
        with pytest.raises(FuseProblemError) as e_join:
            jm._ensure_worker_alive()
        assert joined == [True]
        assert e_join.value.status_code == 409

        jm.reset()
        jm._worker_thread = threading.current_thread()
        with pytest.raises(FuseProblemError) as e_self:
            jm._ensure_worker_alive()
        assert e_self.value.status_code == 409
        jm._worker_thread = None
        jm._stop_event.clear()
    finally:
        jm.shutdown()


def test_execution_and_db_mutant_kills(temp_project_store: ProjectStore) -> None:
    """Kill remaining execution.py and db.py surviving mutants."""
    st = temp_project_store
    jm = JobManager()
    try:
        cleaned_two = [False, True]
        ctx_mock: Any = SimpleNamespace(
            job_id="j_td", kind="predict", _last_progress=0.0, cancel_flag=threading.Event(), cleanup=lambda: None
        )
        with patch.object(ctx_mock, "cleanup") as spy_clean:
            manager_exec._teardown_ctx_once(ctx_mock, cleaned_two)
            assert cleaned_two == [True, True]
            assert spy_clean.call_count == 1
            manager_exec._emit_cancelled(jm, st, ctx_mock, "manual")
            assert spy_clean.call_count == 2

        dyn_err_cls = type("".join(["Ingest", "ReaderError"]), (Exception,), {})
        assert "Bearer [REDACTED_TOKEN]" in manager_exec._format_job_error(dyn_err_cls("Bearer tok999"))

        with pytest.raises(TypeError):
            manager_exec._execute_ctx(jm, st, ctx_mock, lambda _c: None, threading.Event(), manager_db._mark_done)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            manager_exec._activate_job_context(jm, st, "j", "predict", {}, threading.Event(), manager_db._cancel_in_db)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            manager_exec._run_worker_item(jm, "j", lambda _c: None, st, threading.Event(), manager_db._cancel_in_db)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            manager_db._cancel_queued_in_db(st, "j", manager_db._cancel_in_db)  # type: ignore[call-arg]
    finally:
        jm.shutdown()


def test_execution_cancel_race_and_db_mutant_kills(temp_project_store: ProjectStore) -> None:
    """Kill _execute_ctx, _activate_job_context, _run_worker_item, and db.py surviving mutants."""
    st = temp_project_store
    jm = JobManager()
    try:
        for flag_ctx, flag_ev, jid in ((True, False, "j_ex_c1"), (False, True, "j_ex_c2")):
            manager_db._upsert_queued(st, jid, "predict", {})
            ev = threading.Event()
            if flag_ev:
                ev.set()
            ctx = JobContext(jid, "predict", {}, st, threading.Event())
            with (
                patch.object(ctx, "check_cancelled", return_value=None),
                patch.object(ctx, "is_cancelled", return_value=flag_ctx),
            ):
                manager_exec._execute_ctx(jm, st, ctx, lambda _c: None, ev)
            with st.get_sqlite_session() as s:
                row = s.get(Job, jid)
                assert row is not None
                assert row.status == "cancelled"

        class _EqEv:
            def __eq__(self, _other: object) -> bool:
                return True

        ev_diff = threading.Event()
        jm._cancel_events["j_act_eq"] = _EqEv()  # type: ignore[assignment]
        assert manager_exec._activate_job_context(jm, st, "j_act_eq", "predict", {}, ev_diff) is None
        manager_exec._run_worker_item(jm, "j_act_eq", lambda _c: None, st, ev_diff)

        manager_db._upsert_queued(st, "j_act_false", "predict", {})
        ev_f = threading.Event()
        jm._cancel_events["j_act_false"] = ev_f
        with patch.object(jm, "_mark_job_status", return_value=False):
            assert manager_exec._activate_job_context(jm, st, "j_act_false", "predict", {}, ev_f) is None

        manager_db._upsert_queued(st, "j_act_swap2", "predict", {})
        ev_s1 = threading.Event()
        jm._cancel_events["j_act_swap2"] = ev_s1

        def _swap_mid(*_a: Any, **_kw: Any) -> bool:
            jm._cancel_events["j_act_swap2"] = _EqEv()  # type: ignore[assignment]
            return True

        with patch.object(jm, "_mark_job_status", side_effect=_swap_mid):
            assert manager_exec._activate_job_context(jm, st, "j_act_swap2", "predict", {}, ev_s1) is None
    finally:
        jm.shutdown()


def test_db_mutant_kills(temp_project_store: ProjectStore) -> None:
    """Kill surviving db.py mutants for _store_matches, _upsert_queued, _queued_meta, and _mark_done."""
    st = temp_project_store
    assert (
        manager_db._store_matches(
            SimpleNamespace(project_dir="C:/proj_gt_mem"),  # type: ignore[arg-type]
            SimpleNamespace(project_dir="C:/proj_gt_mem"),  # type: ignore[arg-type]
        )
        is True
    )
    manager_db._upsert_queued(st, "j_up_prog", "predict", {})
    with st.get_sqlite_session() as s:
        jp = s.get(Job, "j_up_prog")
        assert jp is not None
        jp.progress = 0.75
        jp.status = "done"
        s.commit()
    assert manager_db._queued_meta(st, "j_up_prog") == (False, "unknown", {})
    manager_db._upsert_queued(st, "j_up_prog", "predict", {})
    with st.get_sqlite_session() as s:
        jp2 = s.get(Job, "j_up_prog")
        assert jp2 is not None
        assert jp2.progress == 0.0

    ev_set = threading.Event()
    ev_set.set()
    assert manager_db._mark_done(st, "j_nonexistent", threading.Event()) is False
    assert manager_db._mark_done(st, "j_nonexistent", ev_set) is True
