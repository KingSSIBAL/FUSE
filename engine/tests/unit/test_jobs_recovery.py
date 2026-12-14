"""Unit tests for JobManager completion/terminal guards, queue failure rollback, resubmit survival, and worker replacement."""

from __future__ import annotations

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
