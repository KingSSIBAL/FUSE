"""Unit tests for PR 3.1b coverage-guided fork mutation executor, cr_cov_select routing, and run_mutation.ps1 dedup."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from cosmic_ray.work_item import TestOutcome as CrTestOutcome
from cosmic_ray.work_item import WorkerOutcome

if TYPE_CHECKING:
    from collections.abc import Generator

    from _pytest.monkeypatch import MonkeyPatch

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CHILD_ENV_KEYS = (
    "FUSE_MUTATION_DUCKDB_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "HYPOTHESIS_PROFILE",
    "FUSE_RESOURCES_DIR",
)


@pytest.fixture(autouse=True)
def _restore_child_env() -> Generator[None, None, None]:
    saved = {k: os.environ.get(k) for k in _CHILD_ENV_KEYS}
    try:
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _load_tool(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / "tools" / filename)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pwsh_cmd(*extra_args: str) -> list[str]:
    exe = shutil.which("pwsh") or "powershell.exe"
    cmd = [exe, "-NoLogo", "-NoProfile"]
    if sys.platform == "win32":
        cmd.extend(["-ExecutionPolicy", "Bypass"])
    cmd.extend(extra_args)
    return cmd


def _create_synthetic_pkg(tmp_path: Path) -> tuple[Path, Path, Path]:
    eng = tmp_path / "engine"
    pkg = eng / "src" / "sample_fork_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("PKG_FLAG = True\n", encoding="utf-8")
    (pkg / "sibling.py").write_text("SIBLING_VAL = 7\n", encoding="utf-8")
    mod_file = pkg / "calc.py"
    mod_file.write_text(
        "from pathlib import Path\n"
        "from sample_fork_pkg.sibling import SIBLING_VAL\n\n"
        "def add_with_sibling(x: int) -> int:\n"
        "    return x + SIBLING_VAL\n\n"
        "def is_enabled() -> bool:\n"
        "    return True\n\n"
        "def own_file() -> str:\n"
        "    return str(Path(__file__).resolve())\n",
        encoding="utf-8",
    )
    tests_dir = eng / "tests"
    tests_dir.mkdir(parents=True)
    test_file = tests_dir / "test_calc.py"
    test_file.write_text(
        "import subprocess, sys\n"
        "from sample_fork_pkg import PKG_FLAG, calc\n\n"
        "def test_add_and_file() -> None:\n"
        "    assert calc.add_with_sibling(3) == 10\n"
        "    assert calc.own_file().endswith('calc.py')\n"
        "    assert PKG_FLAG is True\n\n"
        "def test_enabled_only() -> None:\n"
        "    assert calc.is_enabled() is True\n\n"
        "def test_subprocess_sees_overlay() -> None:\n"
        "    proc = subprocess.run(\n"
        "        [sys.executable, '-c', 'from sample_fork_pkg import calc; print(calc.is_enabled())'],\n"
        "        capture_output=True, text=True, check=True,\n"
        "    )\n"
        "    assert proc.stdout.strip() == 'True'\n",
        encoding="utf-8",
    )
    return (eng, mod_file, test_file)


def _clear_fork_unsafe_modules(monkeypatch: MonkeyPatch) -> None:
    for mod_name in ("duckdb", "pyarrow"):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)


def test_fork_safety_invariant_fails_closed_when_multithreaded(monkeypatch: MonkeyPatch) -> None:
    """Verify assert_fork_safe, preimport_fork_safe_modules, and run_fork_pool reject >1 thread and duckdb/pyarrow."""
    fork_mod = _load_tool("fuse_test_fork_safety", "run_mutation_fork.py")
    assert threading.active_count() == 1
    assert "splink" not in fork_mod.FORK_PREIMPORT_MODULES

    # Reject C++ thread-pool modules (duckdb/pyarrow) before fork
    _clear_fork_unsafe_modules(monkeypatch)
    fork_mod.assert_fork_safe()
    for bad_mod in ("duckdb", "pyarrow"):
        monkeypatch.setitem(sys.modules, bad_mod, object())
        with pytest.raises(RuntimeError, match=f"fork-unsafe modules loaded.*{bad_mod}"):
            fork_mod.assert_fork_safe()
        monkeypatch.delitem(sys.modules, bad_mod, raising=False)

    # Fresh interpreter preimport leaves duckdb, pyarrow, and fused_engine unloaded with 1 thread
    probe = (
        "import importlib.util, json, sys, threading; "
        f"spec = importlib.util.spec_from_file_location('rmf', {str(_REPO_ROOT / 'tools/run_mutation_fork.py')!r}); "
        "m = importlib.util.module_from_spec(spec); sys.modules['rmf'] = m; spec.loader.exec_module(m); "
        "m.preimport_fork_safe_modules(); "
        "print(json.dumps({'threads': threading.active_count(), 'duckdb': 'duckdb' in sys.modules, "
        "'pyarrow': 'pyarrow' in sys.modules, 'fused': any(k == 'fused_engine' or k.startswith('fused_engine.') for k in sys.modules)}))"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip()) == {"threads": 1, "duckdb": False, "pyarrow": False, "fused": False}

    ready = threading.Event()
    release = threading.Event()

    def _bg() -> None:
        ready.set()
        release.wait(timeout=5.0)

    worker = threading.Thread(target=_bg, daemon=True)
    worker.start()
    try:
        assert ready.wait(timeout=2.0)
        assert threading.active_count() > 1
        with pytest.raises(RuntimeError, match="active threads"):
            fork_mod.assert_fork_safe()
        with pytest.raises(RuntimeError, match="active threads"):
            fork_mod.preimport_fork_safe_modules()

        fork_called = False

        def _fake_fork() -> int:
            nonlocal fork_called
            fork_called = True
            return 12345

        monkeypatch.setattr(os, "fork", _fake_fork, raising=False)
        item = fork_mod.ForkWorkItem(job_id="j1", mutations=(), targets=("tests/test_x.py",))
        with pytest.raises(RuntimeError, match="active threads"):
            fork_mod.run_fork_pool([item], engine_root=_REPO_ROOT / "engine", timeout=15.0, workers=1)
        assert fork_called is False
    finally:
        release.set()
        worker.join(timeout=2.0)


def test_sigalrm_timeout_unwinds_and_returns_killed_verdict(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Verify SIGALRM timeout unwinds even through broad except Exception handlers and reports KILLED/timeout."""
    fork_mod = _load_tool("fuse_test_fork_sigalrm", "run_mutation_fork.py")
    assert fork_mod.compute_alarm_seconds(2.1) == 15
    assert fork_mod.compute_alarm_seconds(15.0) == 15
    assert fork_mod.compute_alarm_seconds(22.1) == 23

    eng, mod_file, _ = _create_synthetic_pkg(tmp_path)
    spec = fork_mod.ForkMutationSpec(
        module_path=mod_file.relative_to(eng), operator_name="core/ReplaceTrueWithFalse", occurrence=0, operator_args={}
    )
    item = fork_mod.ForkWorkItem(job_id="j_to", mutations=(spec,), targets=("tests/test_calc.py",))

    registered: dict[str, Any] = {"handler": None, "alarms": [], "restored": False}
    prev_sentinel = object()

    def _fake_signal(sig: int, handler: Any) -> Any:
        assert sig == 14
        if handler is prev_sentinel:
            registered["restored"] = True
            return registered["handler"]
        registered["handler"] = handler
        return prev_sentinel

    def _fake_alarm(secs: int) -> int:
        registered["alarms"].append(secs)
        return 0

    def _hanging_runner(argv: list[str]) -> int:
        registered["argv"] = list(argv)
        try:
            registered["handler"](14, None)
        except Exception:
            return 0
        return 0

    monkeypatch.setattr(signal, "SIGALRM", 14, raising=False)
    monkeypatch.setattr(signal, "signal", _fake_signal)
    monkeypatch.setattr(signal, "alarm", _fake_alarm, raising=False)

    verdict = fork_mod.run_mutant_in_process(item, engine_root=eng, timeout=18.2, pytest_runner=_hanging_runner)
    assert verdict["worker_outcome"] == WorkerOutcome.NORMAL.value
    assert verdict["test_outcome"] == CrTestOutcome.KILLED.value
    assert verdict["output"] == "timeout"
    assert "-    return True" in str(verdict["diff"])
    assert any(a.startswith("--basetemp=") and a.endswith("pytest-tmp") for a in registered["argv"])
    assert registered["alarms"] == [19, 0]
    assert registered["restored"] is True


def test_parse_child_verdict_handles_normal_abnormal_malformed_and_timeout() -> None:
    """Verify pipe verdict decoding maps normal, empty/crashed, malformed, and timeout cases accurately."""
    fork_mod = _load_tool("fuse_test_fork_verdict", "run_mutation_fork.py")

    ok_raw = json.dumps(
        {"worker_outcome": "normal", "test_outcome": "killed", "output": "1 failed", "diff": "-a\n+b"}
    ).encode("utf-8")
    res_ok = fork_mod.parse_child_verdict(ok_raw, wait_status=0, timed_out=False)
    assert res_ok.worker_outcome == WorkerOutcome.NORMAL
    assert res_ok.test_outcome == CrTestOutcome.KILLED
    assert res_ok.is_killed is True
    assert res_ok.diff == "-a\n+b"

    res_empty = fork_mod.parse_child_verdict(b"", wait_status=11, timed_out=False)
    assert res_empty.worker_outcome == WorkerOutcome.ABNORMAL
    assert res_empty.test_outcome is None
    assert "wait_status=11" in str(res_empty.output)

    res_bad = fork_mod.parse_child_verdict(b"{not-json", wait_status=1, timed_out=False)
    assert res_bad.worker_outcome == WorkerOutcome.ABNORMAL
    assert "malformed" in str(res_bad.output)

    res_to = fork_mod.parse_child_verdict(b"", wait_status=9, timed_out=True)
    assert res_to.worker_outcome == WorkerOutcome.NORMAL
    assert res_to.test_outcome == CrTestOutcome.KILLED
    assert res_to.output == "timeout"


class _FakeForkHarness:
    """Deterministic POSIX fork/pipe/killpg simulator for testing run_fork_pool on any OS."""

    def __init__(self, items: list[Any], payloads: dict[str, bytes | None]) -> None:
        self._items = items
        self._payloads = payloads
        self._orig_pipe = os.pipe
        self.pid_seq = 5000
        self.last_w = -1
        self.live: set[int] = set()
        self.max_live = 0
        self.signals: list[tuple[int, int]] = []
        self.open_w: dict[int, int] = {}
        self.hang_fds: set[int] = set()

    def pipe(self) -> tuple[int, int]:
        r_fd, w_fd = self._orig_pipe()
        self.last_w = w_fd
        return (r_fd, w_fd)

    def fork(self) -> int:
        self.pid_seq += 1
        pid = self.pid_seq
        jid = self._items[pid - 5001].job_id
        data = self._payloads[jid]
        if data is None:
            self.open_w[pid] = os.dup(self.last_w)
        elif data:
            os.write(self.last_w, data)
        self.live.add(pid)
        self.max_live = max(self.max_live, len(self.live))
        return pid

    def wait_readable(self, fds: list[int], timeout: float) -> list[int]:
        ready = [fd for fd in fds if fd not in self.hang_fds]
        if not ready and timeout > 0:
            time.sleep(min(timeout, 0.02))
        return ready

    def killpg(self, pid: int, sig: int) -> None:
        self.signals.append((pid, sig))
        if (dup_w := self.open_w.pop(pid, None)) is not None:
            os.close(dup_w)

    def waitpid(self, pid: int, flags: int) -> tuple[int, int]:
        if flags != 0 and pid in self.open_w:
            return (0, 0)
        self.live.discard(pid)
        return (pid, 0)


def test_run_fork_pool_concurrency_abnormal_and_deadline_sigkill(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Verify run_fork_pool caps concurrency, marks empty-pipe crashes ABNORMAL, and sends SIGTERM->SIGKILL on hang."""
    fork_mod = _load_tool("fuse_test_fork_pool", "run_mutation_fork.py")
    items = [
        fork_mod.ForkWorkItem(job_id="j_kill", mutations=(), targets=("t.py",)),
        fork_mod.ForkWorkItem(job_id="j_surv", mutations=(), targets=("t.py",)),
        fork_mod.ForkWorkItem(job_id="j_crash", mutations=(), targets=("t.py",)),
        fork_mod.ForkWorkItem(job_id="j_hang", mutations=(), targets=("t.py",)),
    ]
    payloads: dict[str, bytes | None] = {
        "j_kill": json.dumps(
            {"worker_outcome": "normal", "test_outcome": "killed", "output": "fail", "diff": "d"}
        ).encode(),
        "j_surv": json.dumps(
            {"worker_outcome": "normal", "test_outcome": "survived", "output": "ok", "diff": "d"}
        ).encode(),
        "j_crash": b"",
        "j_hang": None,
    }
    harness = _FakeForkHarness(items, payloads)
    _clear_fork_unsafe_modules(monkeypatch)
    monkeypatch.setattr(os, "fork", harness.fork, raising=False)
    monkeypatch.setattr(os, "pipe", harness.pipe)
    monkeypatch.setattr(os, "killpg", harness.killpg, raising=False)
    monkeypatch.setattr(os, "waitpid", harness.waitpid)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(fork_mod, "_KILL_GRACE_SECONDS", 0.05)

    orig_spawn = fork_mod._spawn_child

    def _wrapped_spawn(item: Any, **kwargs: Any) -> Any:
        ch = orig_spawn(item, **kwargs)
        if item.job_id == "j_hang":
            harness.hang_fds.add(ch.read_fd)
        return ch

    monkeypatch.setattr(fork_mod, "_spawn_child", _wrapped_spawn)
    monkeypatch.setattr(fork_mod, "_wait_readable", harness.wait_readable)

    results = fork_mod.run_fork_pool(items, engine_root=tmp_path, timeout=15.0, workers=2, hard_timeout=0.05)
    assert harness.max_live <= 2
    assert results["j_kill"].test_outcome == CrTestOutcome.KILLED
    assert results["j_surv"].test_outcome == CrTestOutcome.SURVIVED
    assert results["j_crash"].worker_outcome == WorkerOutcome.ABNORMAL
    assert results["j_hang"].test_outcome == CrTestOutcome.KILLED
    assert results["j_hang"].output == "timeout"
    assert any(sig == int(signal.SIGTERM) for _, sig in harness.signals)
    assert not harness.live


def _clear_synthetic_modules() -> None:
    for name in [
        k for k in sys.modules if k == "sample_fork_pkg" or k.startswith("sample_fork_pkg.") or k.endswith("test_calc")
    ]:
        sys.modules.pop(name, None)


def test_in_memory_overlay_patches_module_and_subprocess_without_disk_writes(tmp_path: Path) -> None:
    """Verify AST overlay kills in-process and test-spawned subprocess mutants without editing files on disk."""
    fork_mod = _load_tool("fuse_test_fork_overlay", "run_mutation_fork.py")
    eng, mod_file, _ = _create_synthetic_pkg(tmp_path)
    orig_bytes = mod_file.read_bytes()
    bool_spec = fork_mod.ForkMutationSpec(
        module_path=mod_file.relative_to(eng), operator_name="core/ReplaceTrueWithFalse", occurrence=0, operator_args={}
    )
    try:
        kill_item = fork_mod.ForkWorkItem(
            job_id="j_bool", mutations=(bool_spec,), targets=("tests/test_calc.py::test_enabled_only",)
        )
        v_kill = fork_mod.run_mutant_in_process(kill_item, engine_root=eng, timeout=15.0)
        assert v_kill["worker_outcome"] == WorkerOutcome.NORMAL.value
        assert v_kill["test_outcome"] == CrTestOutcome.KILLED.value
        assert mod_file.read_bytes() == orig_bytes
        _clear_synthetic_modules()

        subproc_item = fork_mod.ForkWorkItem(
            job_id="j_subproc", mutations=(bool_spec,), targets=("tests/test_calc.py::test_subprocess_sees_overlay",)
        )
        v_sub = fork_mod.run_mutant_in_process(subproc_item, engine_root=eng, timeout=15.0)
        assert v_sub["worker_outcome"] == WorkerOutcome.NORMAL.value
        assert v_sub["test_outcome"] == CrTestOutcome.KILLED.value
        assert mod_file.read_bytes() == orig_bytes
        _clear_synthetic_modules()

        surv_item = fork_mod.ForkWorkItem(
            job_id="j_surv", mutations=(bool_spec,), targets=("tests/test_calc.py::test_add_and_file",)
        )
        v_surv = fork_mod.run_mutant_in_process(surv_item, engine_root=eng, timeout=15.0)
        assert v_surv["worker_outcome"] == WorkerOutcome.NORMAL.value
        assert v_surv["test_outcome"] == CrTestOutcome.SURVIVED.value
    finally:
        _clear_synthetic_modules()


def test_in_memory_overlay_package_notest_and_reload(tmp_path: Path) -> None:
    """Verify __init__.py overlay preserves sibling imports, out-of-range occurrence gives NO_TEST, and reload works."""
    fork_mod = _load_tool("fuse_test_fork_overlay_pkg", "run_mutation_fork.py")
    eng, mod_file, _ = _create_synthetic_pkg(tmp_path)
    pkg_init = mod_file.with_name("__init__.py")
    orig_init_bytes = pkg_init.read_bytes()
    bool_spec = fork_mod.ForkMutationSpec(
        module_path=mod_file.relative_to(eng), operator_name="core/ReplaceTrueWithFalse", occurrence=0, operator_args={}
    )
    try:
        pkg_item = fork_mod.ForkWorkItem(
            job_id="j_pkg",
            mutations=(
                fork_mod.ForkMutationSpec(
                    module_path=pkg_init.relative_to(eng),
                    operator_name="core/ReplaceTrueWithFalse",
                    occurrence=0,
                    operator_args={},
                ),
            ),
            targets=("tests/test_calc.py::test_add_and_file",),
        )
        v_pkg = fork_mod.run_mutant_in_process(pkg_item, engine_root=eng, timeout=15.0)
        assert v_pkg["test_outcome"] == CrTestOutcome.KILLED.value
        assert pkg_init.read_bytes() == orig_init_bytes
        _clear_synthetic_modules()

        notest_item = fork_mod.ForkWorkItem(
            job_id="j_none",
            mutations=(
                fork_mod.ForkMutationSpec(
                    module_path=mod_file.relative_to(eng),
                    operator_name="core/ReplaceTrueWithFalse",
                    occurrence=99,
                    operator_args={},
                ),
            ),
            targets=("tests/test_calc.py",),
        )
        v_none = fork_mod.run_mutant_in_process(notest_item, engine_root=eng, timeout=15.0)
        assert v_none["worker_outcome"] == WorkerOutcome.NO_TEST.value
        assert v_none["test_outcome"] is None

        src_dir = str((eng / "src").resolve())
        sys.path.insert(0, src_dir)
        try:
            calc_mod = importlib.import_module("sample_fork_pkg.calc")
            assert calc_mod.is_enabled() is True
            changes, ok = fork_mod.build_mutated_sources((bool_spec,), eng)
            assert ok is True
            finder, evicted = fork_mod.install_mutation_overlay(changes, eng)
            try:
                reloaded = importlib.import_module("sample_fork_pkg.calc")
                assert reloaded.is_enabled() is False
                reloaded2 = importlib.reload(reloaded)
                assert reloaded2.is_enabled() is False
            finally:
                fork_mod._remove_overlay(finder, evicted)
        finally:
            if src_dir in sys.path:
                sys.path.remove(src_dir)
    finally:
        _clear_synthetic_modules()


def test_execute_fork_plan_closes_workdb_before_preimport_and_persists_results(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Verify execute_fork_plan closes WorkDB before preimport/fork and writes collected verdicts back."""
    fork_mod = _load_tool("fuse_test_fork_lifecycle", "run_mutation_fork.py")
    from cosmic_ray.work_db import WorkDB, use_db
    from cosmic_ray.work_item import MutationSpec, WorkItem, WorkResult

    db = tmp_path / "session.sqlite"
    with use_db(db, WorkDB.Mode.create) as wdb:
        wdb.add_work_item(
            WorkItem.single(
                "job1",
                MutationSpec(
                    module_path="src/fused_engine/governor.py",
                    operator_name="core/ReplaceTrueWithFalse",
                    occurrence=0,
                    start_pos=(1, 0),
                    end_pos=(1, 4),
                ),
            )
        )

    events: list[str] = []

    def _fake_preimport() -> None:
        # Confirm WorkDB SQLite file has no lingering write lock before pre-importing
        with closing(sqlite3.connect(db, timeout=0.1)) as con:
            con.execute("BEGIN IMMEDIATE")
            con.rollback()
        events.append("preimport")

    def _fake_pool(items: list[Any], **kwargs: Any) -> dict[str, WorkResult]:
        assert len(items) == 1
        assert kwargs["workers"] == 3
        events.append("pool")
        return {
            "job1": WorkResult(
                worker_outcome=WorkerOutcome.NORMAL, test_outcome=CrTestOutcome.KILLED, output="ok", diff="d"
            )
        }

    monkeypatch.setattr(fork_mod, "preimport_fork_safe_modules", _fake_preimport)
    monkeypatch.setattr(fork_mod, "run_fork_pool", _fake_pool)

    targeted, fallback = fork_mod.execute_fork_plan(
        db,
        {"job1": ["tests/unit/test_core_runtime.py::test_a"]},
        fallback_tests=["tests/unit/test_core_runtime.py"],
        engine_root=_REPO_ROOT / "engine",
        timeout=20.0,
        workers=3,
        resolve_targets_fn=lambda sel, fb, _root: (list(sel), True) if sel else (list(fb), False),
    )
    assert (targeted, fallback) == (1, 0)
    assert events == ["preimport", "pool"]
    with use_db(db, WorkDB.Mode.open) as wdb:
        stored = dict(wdb.results)
    assert stored["job1"].test_outcome == CrTestOutcome.KILLED


def test_cr_cov_select_executor_routing_and_cache_key_sensitivity(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Verify --executor auto|fork|http|local routing and run_mutation_fork.py cache key sensitivity."""
    sel = _load_tool("fuse_test_cov_select_fork", "cr_cov_select.py")

    # Without os.fork (Windows)
    monkeypatch.delattr(os, "fork", raising=False)
    assert sel.resolve_executor("auto", []) == "local"
    assert sel.resolve_executor("auto", ["http://127.0.0.1:9999"]) == "http"
    assert sel.resolve_executor("local", ["http://127.0.0.1:9999"]) == "local"
    with pytest.raises(RuntimeError, match="requires POSIX"):
        sel.resolve_executor("fork", [])
    with pytest.raises(RuntimeError, match="requires at least one --worker-url"):
        sel.resolve_executor("http", [])
    with pytest.raises(ValueError, match="Unsupported executor"):
        sel.resolve_executor("bogus", [])

    # With os.fork (Linux)
    monkeypatch.setattr(os, "fork", lambda: 0, raising=False)
    assert sel.resolve_executor("auto", []) == "fork"
    assert sel.resolve_executor("auto", ["http://127.0.0.1:9999"]) == "http"
    assert sel.resolve_executor("fork", []) == "fork"

    # Verify execute_plan delegates to fork executor when resolved to 'fork'
    captured: dict[str, Any] = {}

    class _FakeForkMod:
        @staticmethod
        def execute_fork_plan(*args: Any, **kwargs: Any) -> tuple[int, int]:
            captured["args"] = args
            captured["kwargs"] = kwargs
            return (7, 2)

    monkeypatch.setattr(sel, "_load_fork_executor", lambda: _FakeForkMod())
    assert sel.execute_plan(
        tmp_path / "db.sqlite",
        {},
        python_exe=sys.executable,
        fallback_tests=["tests/unit/test_sqlutil.py"],
        engine_root=_REPO_ROOT / "engine",
        timeout=30.0,
        worker_urls=[],
        executor="auto",
        workers=3,
    ) == (7, 2)
    assert captured["kwargs"]["workers"] == 3

    # Cache key must change when tools/run_mutation_fork.py changes
    eng = tmp_path / "engine"
    (eng / "src/fused_engine").mkdir(parents=True)
    (eng / "src/fused_engine/m.py").write_text("X = 1\n", encoding="utf-8")
    (eng / "tests/unit").mkdir(parents=True)
    (eng / "tests/unit/test_m.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (tmp_path / "tools").mkdir(parents=True)
    (tmp_path / "tools/cr_cov_select.py").write_text("# v1\n", encoding="utf-8")
    fork_script = tmp_path / "tools/run_mutation_fork.py"
    fork_script.write_text("# fork v1\n", encoding="utf-8")
    k1 = sel.compute_module_cache_key(tmp_path, "src/fused_engine/m.py", ["tests/unit/test_m.py"])
    fork_script.write_text("# fork v2\n", encoding="utf-8")
    k2 = sel.compute_module_cache_key(tmp_path, "src/fused_engine/m.py", ["tests/unit/test_m.py"])
    assert k1 != k2


def test_run_mutation_ps1_prepass_dedup_linux_fork_hook_and_modmap_hygiene() -> None:
    """Verify run_mutation.ps1 parses cleanly, deduplicates pre-passes, dispatches Linux fork, and has zero duplicate test paths."""
    ps1_path = _REPO_ROOT / "tools/run_mutation.ps1"
    ps1_src = ps1_path.read_text(encoding="utf-8")

    # Wave B.2 pre-pass dedup + cleanup
    assert "$covPrepassCache = @{}" in ps1_src
    assert "$covCacheDirs = [System.Collections.Generic.List[string]]::new()" in ps1_src
    assert "$uniqueTestTokens = @($testTokens | Sort-Object -Unique)" in ps1_src
    assert "Reusing cached coverage pre-pass" in ps1_src
    assert "foreach ($cd in $covCacheDirs)" in ps1_src

    # Linux fork dispatch & Windows http-worker preservation
    assert '$useForkExecutor = (-not $script:IsWin) -and ($env:FUSE_MUTATION_EXECUTOR -ne "http")' in ps1_src
    assert "if (-not $useForkExecutor -and $wCount -gt 1 -and -not $workersStarted)" in ps1_src
    assert '"--executor", $executorArg' in ps1_src
    assert '"--workers", "$wCount"' in ps1_src
    assert '"--kill-history", $killHistoryPath' in ps1_src
    assert "kill-history.json" in ps1_src

    # PowerShell syntax check & zero duplicate test paths across all resolved modules
    parse_cmd = (
        f"$errs = $null; [void][System.Management.Automation.Language.Parser]::ParseFile("
        f"{str(ps1_path)!r}, [ref]$null, [ref]$errs); "
        "if ($errs.Count -gt 0) { $errs | ForEach-Object { [Console]::Error.WriteLine($_.Message) }; exit 1 }"
    )
    proc_parse = subprocess.run(_pwsh_cmd("-Command", parse_cmd), capture_output=True, text=True, check=False)
    assert proc_parse.returncode == 0, proc_parse.stderr

    proc_map = subprocess.run(
        _pwsh_cmd("-File", str(ps1_path), "-DumpModuleMap"), capture_output=True, text=True, check=False
    )
    assert proc_map.returncode == 0, proc_map.stderr
    modmap: dict[str, str] = json.loads(proc_map.stdout)
    for mod, test_str in modmap.items():
        toks = test_str.split()
        assert len(toks) == len(set(toks)), f"Duplicate test path in {mod}: {toks}"
    review_toks = modmap["api/routers/review"].split()
    assert "tests/unit/api/test_review_labels.py" in review_toks
    assert "tests/unit/test_review_labels.py" in review_toks


def test_schemata_worker_loop_runs_batch_captures_killing_test_and_handles_fallback(tmp_path: Path) -> None:
    """Verify persistent schemata worker runs multiple mutants in one collection, captures killing_test, and signals fallback."""
    fork_mod = _load_tool("fuse_test_fork_sch_loop", "run_mutation_fork.py")
    sch_mod = _load_tool("fuse_test_sch_loop", "cr_schemata.py")
    eng, mod_file, _ = _create_synthetic_pkg(tmp_path)
    orig_bytes = mod_file.read_bytes()
    rel = mod_file.relative_to(eng)

    add_spec = fork_mod.ForkMutationSpec(
        module_path=rel, operator_name="core/ReplaceBinaryOperator_Add_Sub", occurrence=0, operator_args={}
    )
    bool_spec = fork_mod.ForkMutationSpec(
        module_path=rel, operator_name="core/ReplaceTrueWithFalse", occurrence=0, operator_args={}
    )
    items = [
        fork_mod.ForkWorkItem(
            job_id="j_add_kill",
            mutations=(add_spec,),
            targets=("tests/test_calc.py::test_enabled_only", "tests/test_calc.py::test_add_and_file"),
        ),
        fork_mod.ForkWorkItem(
            job_id="j_bool_sub", mutations=(bool_spec,), targets=("tests/test_calc.py::test_subprocess_sees_overlay",)
        ),
        fork_mod.ForkWorkItem(
            job_id="j_bool_surv", mutations=(bool_spec,), targets=("tests/test_calc.py::test_add_and_file",)
        ),
        fork_mod.ForkWorkItem(
            job_id="j_missing_target", mutations=(bool_spec,), targets=("tests/test_calc.py::test_does_not_exist",)
        ),
    ]
    compiled = sch_mod.compile_module_schemata(mod_file, items, engine_root=eng)
    assert len(compiled.mutant_id_by_job) == 4

    queue = iter(items)
    ready_events: list[tuple[bool, str]] = []
    verdicts: dict[str, dict[str, Any]] = {}
    try:
        fork_mod.run_schemata_worker_loop(
            compiled,
            collect_targets=("tests/test_calc.py",),
            engine_root=eng,
            timeout=15.0,
            next_item_fn=lambda: next(queue, None),
            emit_verdict_fn=lambda v: verdicts.__setitem__(str(v["job_id"]), v),
            on_ready_fn=lambda ok, err: ready_events.append((ok, err)),
        )
        assert ready_events == [(True, "")]
        assert verdicts["j_add_kill"]["test_outcome"] == CrTestOutcome.KILLED.value
        assert verdicts["j_add_kill"]["killing_test"] == "tests/test_calc.py::test_add_and_file"
        assert verdicts["j_bool_sub"]["test_outcome"] == CrTestOutcome.KILLED.value
        assert verdicts["j_bool_sub"]["killing_test"] == "tests/test_calc.py::test_subprocess_sees_overlay"
        assert verdicts["j_bool_surv"]["test_outcome"] == CrTestOutcome.SURVIVED.value
        assert verdicts["j_bool_surv"]["killing_test"] is None
        assert verdicts["j_missing_target"]["needs_fallback"] is True
        assert mod_file.read_bytes() == orig_bytes
    finally:
        _clear_synthetic_modules()

    # Single-mutant fallback path also captures killing_test
    try:
        v_single = fork_mod.run_mutant_in_process(
            fork_mod.ForkWorkItem(
                job_id="j_single",
                mutations=(bool_spec,),
                targets=("tests/test_calc.py::test_add_and_file", "tests/test_calc.py::test_enabled_only"),
            ),
            engine_root=eng,
            timeout=15.0,
        )
        assert v_single["test_outcome"] == CrTestOutcome.KILLED.value
        assert v_single["killing_test"] == "tests/test_calc.py::test_enabled_only"
    finally:
        _clear_synthetic_modules()


class _FakeSchemataPoolHarness:
    """In-memory NDJSON pipe simulator for testing persistent schemata pool respawn, shutdown grace, and abort."""

    def __init__(self, fork_mod: Any, *, ready_ok: bool = True, hang_on_shutdown: bool = False) -> None:
        self._fork_mod = fork_mod
        self._ready_ok = ready_ok
        self._hang_on_shutdown = hang_on_shutdown
        self.spawn_count = 0
        self.reaped: list[tuple[int, bool]] = []
        self._fd_seq = 9000
        self._buffers: dict[int, bytearray] = {}
        self._closed: set[int] = set()
        self._cmd_to_res: dict[int, int] = {}

    def spawn(self, _compiled: Any, **_kwargs: Any) -> Any:
        self.spawn_count += 1
        self._fd_seq += 2
        cmd_fd, res_fd = self._fd_seq, self._fd_seq + 1
        self._cmd_to_res[cmd_fd] = res_fd
        msg = {"ready": True} if self._ready_ok else {"ready": False, "error": "boom"}
        self._buffers[res_fd] = bytearray((json.dumps(msg) + "\n").encode("utf-8"))
        if not self._ready_ok:
            self._closed.add(res_fd)
        return self._fork_mod._ActiveSchemataWorker(
            pid=7000 + self.spawn_count, cmd_fd=cmd_fd, res_fd=res_fd, buf=bytearray(), deadline=time.monotonic() + 10.0
        )

    def write_all(self, fd: int, payload: bytes) -> None:
        res_fd = self._cmd_to_res[fd]
        jid = json.loads(payload.decode("utf-8"))["job_id"]
        if jid == "j1":
            reply = {
                "job_id": "j1",
                "worker_outcome": "normal",
                "test_outcome": "killed",
                "killing_test": "tests/test_a.py::test_1",
                "output": "fail",
                "diff": "d1",
                "needs_fallback": False,
                "recycle": False,
            }
            self._buffers[res_fd].extend((json.dumps(reply) + "\n").encode("utf-8"))
        elif jid == "j2":
            self._closed.add(res_fd)
        elif jid == "j3":
            self._buffers[res_fd].extend((json.dumps({"job_id": "j3", "needs_fallback": True}) + "\n").encode("utf-8"))

    def close_cmd(self, worker: Any) -> None:
        if worker.cmd_fd >= 0:
            res_fd = self._cmd_to_res.get(worker.cmd_fd)
            worker.cmd_fd = -1
            if worker.in_flight is None:
                worker.deadline = time.monotonic() + self._fork_mod._SHUTDOWN_GRACE_SECONDS
            if not self._hang_on_shutdown and res_fd is not None:
                self._closed.add(res_fd)

    def drain(self, fd: int, buf: bytearray) -> bool:
        if pending := self._buffers.get(fd):
            buf.extend(pending)
            pending.clear()
        return fd in self._closed

    def wait_readable(self, fds: list[int], timeout: float) -> list[int]:
        ready = [f for f in fds if self._buffers.get(f) or f in self._closed]
        if not ready and timeout > 0:
            time.sleep(min(timeout, 0.02))
        return ready

    def reap(self, worker: Any, *, force_kill: bool) -> int:
        self.reaped.append((worker.pid, force_kill))
        return 11

    def attach(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(self._fork_mod, "_spawn_schemata_worker", self.spawn)
        monkeypatch.setattr(self._fork_mod, "_write_all", self.write_all)
        monkeypatch.setattr(self._fork_mod, "_close_worker_cmd", self.close_cmd)
        monkeypatch.setattr(self._fork_mod, "_drain_fd_into", self.drain)
        monkeypatch.setattr(self._fork_mod, "_wait_readable", self.wait_readable)
        monkeypatch.setattr(self._fork_mod, "_close_and_reap_worker", self.reap)


def test_schemata_persistent_pool_crash_respawn_and_abort(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Verify parent schemata pool respawns after mid-batch crash and aborts cleanly on collection failure."""
    fork_mod = _load_tool("fuse_test_fork_sch_pool", "run_mutation_fork.py")
    sch_mod = _load_tool("fuse_test_sch_pool_c", "cr_schemata.py")
    compiled = sch_mod.CompiledSchemata(
        module_name="sample_pkg.mod",
        abs_path=tmp_path / "mod.py",
        is_pkg=False,
        schemata_source="X = 1\n",
        mutant_id_by_job={"j1": 1, "j2": 2, "j3": 3},
        diffs_by_job={"j1": "d1", "j2": "d2", "j3": "d3"},
        fallback_job_ids=(),
    )
    items = [
        fork_mod.ForkWorkItem(job_id="j1", mutations=(), targets=("tests/test_a.py::test_1",)),
        fork_mod.ForkWorkItem(job_id="j2", mutations=(), targets=("tests/test_a.py::test_2",)),
        fork_mod.ForkWorkItem(job_id="j3", mutations=(), targets=("tests/test_a.py::test_3",)),
    ]

    harness = _FakeSchemataPoolHarness(fork_mod, ready_ok=True)
    harness.attach(monkeypatch)
    results: dict[str, Any] = {}
    kills: dict[str, str] = {}
    fb = fork_mod._run_schemata_module_pool(
        compiled,
        items,
        engine_root=tmp_path,
        timeout=15.0,
        workers=1,
        hard_timeout=5.0,
        results=results,
        killing_tests_out=kills,
        pool_overlay_root=tmp_path,
    )
    assert harness.spawn_count == 2
    assert results["j1"].test_outcome == CrTestOutcome.KILLED
    assert kills["j1"] == "tests/test_a.py::test_1"
    assert results["j2"].worker_outcome == WorkerOutcome.ABNORMAL
    assert results["j2"].diff == "d2"
    assert [it.job_id for it in fb] == ["j3"]

    bad_harness = _FakeSchemataPoolHarness(fork_mod, ready_ok=False)
    bad_harness.attach(monkeypatch)
    results_bad: dict[str, Any] = {}
    fb_bad = fork_mod._run_schemata_module_pool(
        compiled,
        items,
        engine_root=tmp_path,
        timeout=15.0,
        workers=1,
        hard_timeout=5.0,
        results=results_bad,
        killing_tests_out=None,
        pool_overlay_root=tmp_path,
    )
    assert results_bad == {}
    assert [it.job_id for it in fb_bad] == ["j1", "j2", "j3"]


def test_kill_history_persistence_corrupt_recovery_and_target_ordering(tmp_path: Path) -> None:
    """Verify kill-history atomic merge, corrupt JSON recovery, index-0 promotion, fallback prepend, and cr_schemata cache key."""
    sel = _load_tool("fuse_test_kill_hist", "cr_cov_select.py")

    hist_file = tmp_path / "nested" / "kill-history.json"
    assert sel.load_kill_history(None) == {}
    assert sel.load_kill_history(hist_file) == {}

    hist_file.parent.mkdir(parents=True)
    hist_file.write_text("{corrupt json", encoding="utf-8")
    assert sel.load_kill_history(hist_file) == {}

    hist_file.write_text("[]", encoding="utf-8")
    assert sel.load_kill_history(hist_file) == {}

    k_a = sel.mutant_history_key("src\\fused_engine\\sample.py", "core/Add", 0)
    k_b = sel.mutant_history_key("src/fused_engine/sample.py", "core/Sub", 2)
    assert k_a == "src/fused_engine/sample.py|core/Add|0"
    sel.save_kill_history(hist_file, {k_a: "tests/unit/test_sample.py::test_slow"})
    sel.save_kill_history(hist_file, {k_b: "tests/unit/test_sample.py::test_other"})
    assert sel.load_kill_history(hist_file) == {
        k_a: "tests/unit/test_sample.py::test_slow",
        k_b: "tests/unit/test_sample.py::test_other",
    }

    # Index-0 promotion only when killer is in covering set
    eng = tmp_path / "engine"
    mod_file = eng / "src/fused_engine/sample.py"
    mod_file.parent.mkdir(parents=True)
    mod_file.write_text("def f(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    cov_map = {
        "src/fused_engine/sample.py": {
            2: {"tests/unit/test_sample.py::test_fast|run", "tests/unit/test_sample.py::test_slow|run"}
        }
    }
    durations = {"tests.unit.test_sample::test_fast": 0.01, "tests.unit.test_sample::test_slow": 1.20}
    ordered_default = sel.select_tests_for_work_item(
        [("src/fused_engine/sample.py", 2, 2)], cov_map, durations, engine_root=eng, stmt_cache={}
    )
    assert ordered_default == ["tests/unit/test_sample.py::test_fast", "tests/unit/test_sample.py::test_slow"]

    ordered_promoted = sel.select_tests_for_work_item(
        [("src/fused_engine/sample.py", 2, 2)],
        cov_map,
        durations,
        engine_root=eng,
        stmt_cache={},
        kill_history={k_a: "tests/unit/test_sample.py::test_slow"},
        history_key=k_a,
    )
    assert ordered_promoted == ["tests/unit/test_sample.py::test_slow", "tests/unit/test_sample.py::test_fast"]

    # Non-covering historical killer must NOT be injected
    ordered_noncov = sel.select_tests_for_work_item(
        [("src/fused_engine/sample.py", 2, 2)],
        cov_map,
        durations,
        engine_root=eng,
        stmt_cache={},
        kill_history={k_a: "tests/unit/test_sample.py::test_uncovered"},
        history_key=k_a,
    )
    assert ordered_noncov == ["tests/unit/test_sample.py::test_fast", "tests/unit/test_sample.py::test_slow"]

    # Fallback prepend deduplicates and guards against unknown/out-of-scope/deleted killers
    (eng / "tests/unit").mkdir(parents=True)
    (eng / "tests/unit/test_sample.py").write_text("def test_x(): pass\n", encoding="utf-8")
    fb_targets, is_targeted = sel._resolve_targets(
        None,
        ["tests/unit/test_sample.py"],
        eng,
        use_abs=False,
        fallback_killer="tests/unit/test_sample.py::test_slow",
        known_tests={"tests/unit/test_sample.py::test_slow"},
    )
    assert is_targeted is False
    assert fb_targets == ["tests/unit/test_sample.py::test_slow", "tests/unit/test_sample.py"]

    fb_stale, _ = sel._resolve_targets(
        None,
        ["tests/unit/test_sample.py"],
        eng,
        use_abs=False,
        fallback_killer="tests/unit/test_sample.py::test_deleted",
        known_tests={"tests/unit/test_sample.py::test_slow"},
    )
    assert fb_stale == ["tests/unit/test_sample.py"]

    # Cache key changes when tools/cr_schemata.py changes
    (tmp_path / "tools").mkdir(parents=True)
    schemata_script = tmp_path / "tools/cr_schemata.py"
    schemata_script.write_text("# v1\n", encoding="utf-8")
    h1 = sel.compute_module_cache_key(tmp_path, "src/fused_engine/sample.py", ["tests/unit/test_sample.py"])
    schemata_script.write_text("# v2\n", encoding="utf-8")
    h2 = sel.compute_module_cache_key(tmp_path, "src/fused_engine/sample.py", ["tests/unit/test_sample.py"])
    assert h1 != h2


def test_schemata_worker_clears_lru_caches_and_preserves_kill_on_teardown_error(tmp_path: Path) -> None:
    """Verify warm workers clear @lru_cache across mutants and preserve KILLED when post-kill teardown raises."""
    fork_mod = _load_tool("fuse_test_fork_lru", "run_mutation_fork.py")
    sch_mod = _load_tool("fuse_test_sch_lru", "cr_schemata.py")
    eng = tmp_path / "engine"
    pkg = eng / "src" / "lru_sch_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod_file = pkg / "cached.py"
    mod_file.write_text(
        "from functools import lru_cache\n\n"
        "@lru_cache(maxsize=16)\n"
        "def cached_add(x: int) -> int:\n"
        "    return x + 10\n\n"
        "class Helper:\n"
        "    @staticmethod\n"
        "    @lru_cache(maxsize=16)\n"
        "    def cached_mul(x: int) -> int:\n"
        "        return x * 3\n\n"
        "def other_flag() -> bool:\n"
        "    return True\n",
        encoding="utf-8",
    )
    tests_dir = eng / "tests"
    tests_dir.mkdir(parents=True)
    (tests_dir / "test_cached.py").write_text(
        "import pytest\n"
        "from lru_sch_pkg import cached\n\n"
        "@pytest.fixture(scope='module')\n"
        "def broken_on_mutant_teardown():\n"
        "    yield\n"
        "    if not cached.other_flag():\n"
        "        raise RuntimeError('teardown failed under mutant')\n\n"
        "def test_cached_vals() -> None:\n"
        "    assert cached.cached_add(5) == 15\n"
        "    assert cached.Helper.cached_mul(4) == 12\n\n"
        "def test_flag_fail(broken_on_mutant_teardown) -> None:\n"
        "    assert cached.other_flag() is True\n\n"
        "def test_after_flag(broken_on_mutant_teardown) -> None:\n"
        "    assert True\n",
        encoding="utf-8",
    )
    rel = mod_file.relative_to(eng)
    items = [
        # Mutant 1: populates @lru_cache with unmutated cached_add(5)==15 and Helper.cached_mul(4)==12
        fork_mod.ForkWorkItem(
            job_id="j_warm_cache",
            mutations=(
                fork_mod.ForkMutationSpec(
                    module_path=rel, operator_name="core/ReplaceTrueWithFalse", occurrence=0, operator_args={}
                ),
            ),
            targets=("tests/test_cached.py::test_cached_vals",),
        ),
        # Mutant 2: mutates cached_add body (+ -> -); MUST NOT hit cached 15 from mutant 1!
        fork_mod.ForkWorkItem(
            job_id="j_add_mut",
            mutations=(
                fork_mod.ForkMutationSpec(
                    module_path=rel, operator_name="core/ReplaceBinaryOperator_Add_Sub", occurrence=0, operator_args={}
                ),
            ),
            targets=("tests/test_cached.py::test_cached_vals",),
        ),
        # Mutant 3: mutates Helper.cached_mul body (* -> +); MUST NOT hit cached 12!
        fork_mod.ForkWorkItem(
            job_id="j_mul_mut",
            mutations=(
                fork_mod.ForkMutationSpec(
                    module_path=rel, operator_name="core/ReplaceBinaryOperator_Mul_Add", occurrence=0, operator_args={}
                ),
            ),
            targets=("tests/test_cached.py::test_cached_vals",),
        ),
        # Mutant 4: test_flag_fail kills mutant AND module fixture teardown raises; must stay KILLED + recycle=True
        fork_mod.ForkWorkItem(
            job_id="j_td_err",
            mutations=(
                fork_mod.ForkMutationSpec(
                    module_path=rel, operator_name="core/ReplaceTrueWithFalse", occurrence=0, operator_args={}
                ),
            ),
            targets=("tests/test_cached.py::test_flag_fail", "tests/test_cached.py::test_after_flag"),
        ),
    ]
    compiled = sch_mod.compile_module_schemata(mod_file, items, engine_root=eng)
    verdicts: dict[str, dict[str, Any]] = {}
    queue = iter(items)
    try:
        fork_mod.run_schemata_worker_loop(
            compiled,
            collect_targets=("tests/test_cached.py",),
            engine_root=eng,
            timeout=15.0,
            next_item_fn=lambda: next(queue, None),
            emit_verdict_fn=lambda v: verdicts.__setitem__(str(v["job_id"]), v),
        )
        assert verdicts["j_warm_cache"]["test_outcome"] == CrTestOutcome.SURVIVED.value
        assert verdicts["j_add_mut"]["test_outcome"] == CrTestOutcome.KILLED.value
        assert verdicts["j_mul_mut"]["test_outcome"] == CrTestOutcome.KILLED.value
        assert verdicts["j_td_err"]["worker_outcome"] == WorkerOutcome.NORMAL.value
        assert verdicts["j_td_err"]["test_outcome"] == CrTestOutcome.KILLED.value
        assert verdicts["j_td_err"]["killing_test"] == "tests/test_cached.py::test_flag_fail"
        assert verdicts["j_td_err"]["recycle"] is True
    finally:
        for name in [
            k for k in sys.modules if k == "lru_sch_pkg" or k.startswith("lru_sch_pkg.") or k.endswith("test_cached")
        ]:
            sys.modules.pop(name, None)


def test_schemata_pool_handles_malformed_verdict() -> None:
    """Verify malformed schemata verdict dicts map to ABNORMAL and recycle without raising."""
    fork_mod = _load_tool("fuse_test_fork_sch_malformed", "run_mutation_fork.py")
    worker = fork_mod._ActiveSchemataWorker(
        pid=8001,
        cmd_fd=10,
        res_fd=11,
        buf=bytearray(),
        deadline=time.monotonic() + 10.0,
        ready=True,
        in_flight=fork_mod.ForkWorkItem(job_id="j_bad", mutations=(), targets=("t.py",)),
    )
    bad_results: dict[str, Any] = {}
    abort_mod, recycle = fork_mod._process_schemata_line(
        worker,
        json.dumps({"job_id": "j_bad", "worker_outcome": "bogus_outcome"}).encode("utf-8"),
        results=bad_results,
        killing_tests_out=None,
        needs_fallback=[],
    )
    assert abort_mod is False
    assert recycle is True
    assert bad_results["j_bad"].worker_outcome == WorkerOutcome.ABNORMAL


def test_schemata_pool_reaps_hung_shutdown_worker(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Verify shutting-down workers with cmd_fd == -1 expire after shutdown grace and are force-killed cleanly."""
    fork_mod = _load_tool("fuse_test_fork_sch_hung", "run_mutation_fork.py")
    sch_mod = _load_tool("fuse_test_sch_hung_c", "cr_schemata.py")
    compiled = sch_mod.CompiledSchemata(
        module_name="sample_pkg.mod",
        abs_path=tmp_path / "mod.py",
        is_pkg=False,
        schemata_source="X = 1\n",
        mutant_id_by_job={"j1": 1},
        diffs_by_job={"j1": "d1"},
        fallback_job_ids=(),
    )
    monkeypatch.setattr(fork_mod, "_SHUTDOWN_GRACE_SECONDS", 0.02)
    harness = _FakeSchemataPoolHarness(fork_mod, ready_ok=True, hang_on_shutdown=True)
    harness.attach(monkeypatch)
    results: dict[str, Any] = {}
    fb = fork_mod._run_schemata_module_pool(
        compiled,
        [fork_mod.ForkWorkItem(job_id="j1", mutations=(), targets=("tests/test_a.py::test_1",))],
        engine_root=tmp_path,
        timeout=15.0,
        workers=1,
        hard_timeout=5.0,
        results=results,
        killing_tests_out=None,
        pool_overlay_root=tmp_path,
    )
    assert fb == []
    assert results["j1"].test_outcome == CrTestOutcome.KILLED
    assert harness.reaped == [(7001, True)]


def test_schemata_resets_engine_caches_sql_traces_and_cross_module_lru(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Verify warm schemata workers clear fused_engine.cache, _SQL_TRACE_BUFFER, and cross-module @lru_cache."""
    import types
    from functools import lru_cache

    from fused_engine import cache as engine_cache
    from fused_engine.jobs import context as jobs_ctx

    fork_mod = _load_tool("fuse_test_fork_engine_reset", "run_mutation_fork.py")
    sch_mod = _load_tool("fuse_test_sch_engine_reset", "cr_schemata.py")

    # Synthetic cross-module @lru_cache living in a loaded fused_engine.* module (NOT the mutated module)
    cross_mod = types.ModuleType("fused_engine._test_cross_lru_probe")

    @lru_cache(maxsize=16)
    def _cross_cached(v: int) -> int:
        return v

    cross_mod._cross_cached = _cross_cached  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fused_engine._test_cross_lru_probe", cross_mod)

    eng = tmp_path / "engine"
    pkg = eng / "src" / "state_sch_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod_file = pkg / "worker_mod.py"
    mod_file.write_text(
        "import sys\n"
        "from fused_engine import cache as engine_cache\n"
        "from fused_engine.jobs import context as jobs_ctx\n\n"
        "@engine_cache.cache(namespace='probe')\n"
        "def cached_sum(x: int) -> int:\n"
        "    return x + 5\n\n"
        "def record_if_enabled(enabled: bool) -> None:\n"
        "    if enabled:\n"
        "        jobs_ctx._record_trace('j_probe', 1.0, 'ok', raw_sql='SELECT 1')\n\n"
        "def cached_cross(x: int) -> int:\n"
        "    return int(sys.modules['fused_engine._test_cross_lru_probe']._cross_cached(x))\n",
        encoding="utf-8",
    )
    tests_dir = eng / "tests"
    tests_dir.mkdir(parents=True)
    (tests_dir / "test_state.py").write_text(
        "from fused_engine.jobs import context as jobs_ctx\n"
        "from state_sch_pkg import worker_mod\n\n"
        "def test_cache_and_trace() -> None:\n"
        "    assert worker_mod.cached_sum(10) == 15\n"
        "    worker_mod.record_if_enabled(True)\n"
        "    assert len(jobs_ctx.get_recent_sql_traces()) == 1\n"
        "    assert worker_mod.cached_cross(7) == 7\n",
        encoding="utf-8",
    )
    rel = mod_file.relative_to(eng)
    items = [
        # Mutant 1: populates engine_cache._CACHE, _SQL_TRACE_BUFFER, and cross-module @lru_cache
        fork_mod.ForkWorkItem(
            job_id="j_warm_state",
            mutations=(
                fork_mod.ForkMutationSpec(
                    module_path=rel, operator_name="core/ReplaceTrueWithFalse", occurrence=0, operator_args={}
                ),
            ),
            targets=("tests/test_state.py::test_cache_and_trace",),
        ),
        # Mutant 2: mutates cached_sum (+ -> -); MUST NOT hit cached 15 from Mutant 1
        fork_mod.ForkWorkItem(
            job_id="j_cache_mut",
            mutations=(
                fork_mod.ForkMutationSpec(
                    module_path=rel, operator_name="core/ReplaceBinaryOperator_Add_Sub", occurrence=0, operator_args={}
                ),
            ),
            targets=("tests/test_state.py::test_cache_and_trace",),
        ),
        # Mutant 3: negates `if enabled:` (AddNot); MUST NOT survive via stale _SQL_TRACE_BUFFER entry from Mutant 1
        fork_mod.ForkWorkItem(
            job_id="j_trace_mut",
            mutations=(
                fork_mod.ForkMutationSpec(module_path=rel, operator_name="core/AddNot", occurrence=0, operator_args={}),
            ),
            targets=("tests/test_state.py::test_cache_and_trace",),
        ),
    ]
    compiled = sch_mod.compile_module_schemata(mod_file, items, engine_root=eng)
    verdicts: dict[str, dict[str, Any]] = {}
    queue = iter(items)
    try:
        fork_mod.run_schemata_worker_loop(
            compiled,
            collect_targets=("tests/test_state.py",),
            engine_root=eng,
            timeout=15.0,
            next_item_fn=lambda: next(queue, None),
            emit_verdict_fn=lambda v: verdicts.__setitem__(str(v["job_id"]), v),
        )
        assert verdicts["j_cache_mut"]["test_outcome"] == CrTestOutcome.KILLED.value
        assert verdicts["j_trace_mut"]["test_outcome"] == CrTestOutcome.KILLED.value
        assert engine_cache.get_cache_size() == 0
        assert jobs_ctx.get_recent_sql_traces() == []
        assert _cross_cached.cache_info().currsize == 0
    finally:
        for name in [
            k for k in sys.modules if k == "state_sch_pkg" or k.startswith("state_sch_pkg.") or k.endswith("test_state")
        ]:
            sys.modules.pop(name, None)


def test_reset_engine_state_recycles_on_leaked_locks_or_broken_reset(monkeypatch: MonkeyPatch) -> None:
    """Verify _reset_engine_state_between_mutants triggers worker recycle on leaked locks or reset errors without importing."""
    import types

    fork_mod = _load_tool("fuse_test_fork_reset_guards", "run_mutation_fork.py")

    # Unloaded module must never be imported
    unloaded = "fused_engine.api.routers.predict.preflight"
    monkeypatch.delitem(sys.modules, unloaded, raising=False)
    assert fork_mod._reset_engine_state_between_mutants("nonexistent_mod") is False
    assert unloaded not in sys.modules

    # Leaked _PROCESS_LOCKS signals should_recycle=True
    fake_locking = types.ModuleType("fused_engine.storage.locking")
    fake_locking._PROCESS_LOCKS = {Path("proj/.fuse.lock"): object()}  # type: ignore[attr-defined]
    fake_locking._PROCESS_LOCKS_GUARD = threading.Lock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fused_engine.storage.locking", fake_locking)
    assert fork_mod._reset_engine_state_between_mutants("nonexistent_mod") is True
    fake_locking._PROCESS_LOCKS.clear()
    assert fork_mod._reset_engine_state_between_mutants("nonexistent_mod") is False

    # Broken reset helper triggers recycle cleanly instead of raising
    fake_logging = types.ModuleType("fused_engine.logging")

    def _boom() -> None:
        raise RuntimeError("mutant broke clear_context_vars")

    fake_logging.clear_context_vars = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fused_engine.logging", fake_logging)
    assert fork_mod._reset_engine_state_between_mutants("nonexistent_mod") is True
    monkeypatch.delitem(sys.modules, "fused_engine.logging")

    # Verify remaining module resets (holdout cache, preflight cursors, deps store, event_bus, job_manager, libraries)
    disposed: list[bool] = []
    calls: list[str] = []

    class _FakeBind:
        def dispose(self) -> None:
            disposed.append(True)

    class _FakeFac:
        def __init__(self) -> None:
            self.kw = {"bind": _FakeBind()}

    class _FakeBus:
        def reset(self) -> None:
            calls.append("bus.reset")

        def set_active_project(self, pid: Any, *, clear_buffer: bool = True) -> None:
            calls.append(f"bus.proj:{pid}:{clear_buffer}")

    class _FakeMgr:
        _worker_thread = None

        def reset(self) -> None:
            calls.append("mgr.reset")

    fake_holdout = types.ModuleType("fused_engine.api.routers.dashboard_holdout_context.labels")
    fake_holdout._HOLDOUT_SCORED_CACHE = {("k",): []}  # type: ignore[attr-defined]
    fake_holdout._HOLDOUT_CACHE_LOCK = threading.Lock()  # type: ignore[attr-defined]
    fake_preflight = types.ModuleType("fused_engine.api.routers.predict.preflight")
    fake_preflight._ACTIVE_PREFLIGHT_CURSORS = {1: object()}  # type: ignore[attr-defined]
    fake_preflight._PREFLIGHT_LOCK = threading.Lock()  # type: ignore[attr-defined]
    fake_deps = types.ModuleType("fused_engine.api.deps")
    fake_deps.set_active_store = lambda s: calls.append(f"deps:{s}")  # type: ignore[attr-defined]
    fake_events = types.ModuleType("fused_engine.jobs.events")
    fake_events.event_bus = _FakeBus()  # type: ignore[attr-defined]
    fake_mgr = types.ModuleType("fused_engine.jobs.manager")
    fake_mgr.job_manager = _FakeMgr()  # type: ignore[attr-defined]
    fake_libs = types.ModuleType("fused_engine.libraries")
    fake_libs._G_FAC = _FakeFac()  # type: ignore[attr-defined]
    fake_libs._G_FAC_LOCK = threading.Lock()  # type: ignore[attr-defined]

    for mname, fmod in (
        ("fused_engine.api.routers.dashboard_holdout_context.labels", fake_holdout),
        ("fused_engine.api.routers.predict.preflight", fake_preflight),
        ("fused_engine.api.deps", fake_deps),
        ("fused_engine.jobs.events", fake_events),
        ("fused_engine.jobs.manager", fake_mgr),
        ("fused_engine.libraries", fake_libs),
    ):
        monkeypatch.setitem(sys.modules, mname, fmod)

    assert fork_mod._reset_engine_state_between_mutants("nonexistent_mod") is False
    assert fake_holdout._HOLDOUT_SCORED_CACHE == {}
    assert fake_preflight._ACTIVE_PREFLIGHT_CURSORS == {}
    assert fake_libs._G_FAC is None
    assert disposed == [True]
    assert calls == ["deps:None", "bus.reset", "bus.proj:None:True", "mgr.reset"]


class _FakeJobManagerStub:
    """Minimal JobManager stub with a real background thread for testing _reset_job_manager_mod."""

    def __init__(self, *, honor_shutdown: bool) -> None:
        self._honor_shutdown = honor_shutdown
        self._stop = threading.Event()
        self._job_stores: dict[str, object] = {}
        self._pending_ids: set[str] = set()
        self._active_ctx: object | None = None
        self.events: list[str] = []
        self._worker_thread: threading.Thread | None = threading.Thread(
            target=lambda: self._stop.wait(timeout=5.0), daemon=True
        )
        self._worker_thread.start()

    def shutdown(self, *, permanent: bool = False) -> None:
        self.events.append(f"shutdown:{permanent}")
        if not self._honor_shutdown:
            return
        self._stop.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None
        self._job_stores.clear()
        self._pending_ids.clear()
        self._active_ctx = None

    def reset(self) -> None:
        self.events.append("reset")

    def cleanup(self) -> None:
        self._stop.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)


def test_reset_job_manager_shuts_down_alive_worker_and_recycles_on_hung_worker(monkeypatch: MonkeyPatch) -> None:
    """Verify _reset_job_manager_mod shuts down alive/active job_manager before reset and recycles only on hung worker."""
    import types

    fork_mod = _load_tool("fuse_test_fork_jm_reset", "run_mutation_fork.py")
    clean_mgr = _FakeJobManagerStub(honor_shutdown=True)
    hung_mgr = _FakeJobManagerStub(honor_shutdown=False)
    fake_mod = types.ModuleType("fused_engine.jobs.manager")
    try:
        # (a) Alive worker with working shutdown(permanent=False) cleans up and returns recycle=False
        fake_mod.job_manager = clean_mgr  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fused_engine.jobs.manager", fake_mod)
        assert fork_mod._reset_engine_state_between_mutants("nonexistent_mod") is False
        assert clean_mgr._worker_thread is None
        assert clean_mgr.events == ["shutdown:False", "reset"]

        # Non-empty tracked state with stopped worker also triggers shutdown(permanent=False)
        clean_mgr.events.clear()
        clean_mgr._job_stores["j1"] = object()
        assert fork_mod._reset_engine_state_between_mutants("nonexistent_mod") is False
        assert clean_mgr._job_stores == {}
        assert clean_mgr.events == ["shutdown:False", "reset"]

        # (b) Hung worker that remains alive after shutdown(permanent=False) returns recycle=True
        fake_mod.job_manager = hung_mgr  # type: ignore[attr-defined]
        assert fork_mod._reset_engine_state_between_mutants("nonexistent_mod") is True
        assert hung_mgr.events == ["shutdown:False", "reset"]
    finally:
        clean_mgr.cleanup()
        hung_mgr.cleanup()


def test_stale_kill_history_phantom_junit_and_pytest_error_codes_fail_closed(tmp_path: Path) -> None:
    """Verify deleted/phantom killers fail closed and pytest exit codes 3/4/5 map to ABNORMAL/INCOMPETENT."""
    sel = _load_tool("fuse_test_cov_fail_closed", "cr_cov_select.py")
    fork_mod = _load_tool("fuse_test_fork_rc_map", "run_mutation_fork.py")

    eng = tmp_path / "engine"
    (eng / "tests/unit").mkdir(parents=True)
    (eng / "tests/unit/test_m.py").write_text("class TestSub:\n    def test_ok(self): pass\n", encoding="utf-8")

    # Fail closed when known_tests is None or empty
    assert sel._killer_matches_fallback("tests/unit/test_m.py::test_ok", ["tests/unit"], None, eng) is False
    assert sel._killer_matches_fallback("tests/unit/test_m.py::test_ok", ["tests/unit"], set(), eng) is False
    # Fail closed when killer file does not exist on disk even if present in known_tests
    deleted = "tests/unit/test_deleted.py::test_old"
    assert sel._killer_matches_fallback(deleted, ["tests/unit"], {deleted}, eng) is False

    # _collect_known_tests rejects phantom TestSub.py paths synthesized from JUnit classnames
    known = sel._collect_known_tests({}, {"tests.unit.test_m.TestSub::test_ok": 0.05}, eng)
    assert known == {"tests/unit/test_m.py::TestSub::test_ok"}
    assert "tests/unit/test_m/TestSub.py::test_ok" not in known

    # run_mutant_in_process maps rc 0->SURVIVED, 1/2->KILLED, 3/4/5->ABNORMAL/INCOMPETENT
    eng2, mod_file, _ = _create_synthetic_pkg(tmp_path / "rc_case")
    spec = fork_mod.ForkMutationSpec(
        module_path=mod_file.relative_to(eng2),
        operator_name="core/ReplaceTrueWithFalse",
        occurrence=0,
        operator_args={},
    )
    item = fork_mod.ForkWorkItem(job_id="j_rc", mutations=(spec,), targets=("tests/test_calc.py",))

    expected = {
        0: (WorkerOutcome.NORMAL.value, CrTestOutcome.SURVIVED.value),
        1: (WorkerOutcome.NORMAL.value, CrTestOutcome.KILLED.value),
        2: (WorkerOutcome.NORMAL.value, CrTestOutcome.KILLED.value),
        3: (WorkerOutcome.ABNORMAL.value, CrTestOutcome.INCOMPETENT.value),
        4: (WorkerOutcome.ABNORMAL.value, CrTestOutcome.INCOMPETENT.value),
        5: (WorkerOutcome.ABNORMAL.value, CrTestOutcome.INCOMPETENT.value),
    }
    for rc, (exp_worker, exp_test) in expected.items():
        verdict = fork_mod.run_mutant_in_process(item, engine_root=eng2, timeout=15.0, pytest_runner=lambda _a, c=rc: c)
        assert (verdict["worker_outcome"], verdict["test_outcome"]) == (exp_worker, exp_test), f"rc={rc}"


def test_schemata_pool_broken_pipe_aborts_without_respawn_and_timeout_preserves_diff(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Verify BrokenPipeError on idle worker aborts to fallback without infinite respawn and hard timeout keeps diff."""
    fork_mod = _load_tool("fuse_test_fork_broken_pipe", "run_mutation_fork.py")
    sch_mod = _load_tool("fuse_test_sch_broken_pipe", "cr_schemata.py")
    compiled = sch_mod.CompiledSchemata(
        module_name="sample_pkg.mod",
        abs_path=tmp_path / "mod.py",
        is_pkg=False,
        schemata_source="X = 1\n",
        mutant_id_by_job={"j1": 1, "j2": 2},
        diffs_by_job={"j1": "diff-j1", "j2": "diff-j2"},
        fallback_job_ids=(),
    )
    items = [
        fork_mod.ForkWorkItem(job_id="j1", mutations=(), targets=("tests/test_a.py::test_1",)),
        fork_mod.ForkWorkItem(job_id="j2", mutations=(), targets=("tests/test_a.py::test_2",)),
    ]

    harness = _FakeSchemataPoolHarness(fork_mod, ready_ok=True)

    def _broken_write(fd: int, _payload: bytes) -> None:
        res_fd = harness._cmd_to_res[fd]
        harness._closed.add(res_fd)
        raise BrokenPipeError("worker died before command")

    harness.attach(monkeypatch)
    monkeypatch.setattr(fork_mod, "_write_all", _broken_write)
    results: dict[str, Any] = {}
    fb = fork_mod._run_schemata_module_pool(
        compiled,
        items,
        engine_root=tmp_path,
        timeout=15.0,
        workers=1,
        hard_timeout=5.0,
        results=results,
        killing_tests_out=None,
        pool_overlay_root=tmp_path,
    )
    assert harness.spawn_count == 1
    assert results == {}
    assert [it.job_id for it in fb] == ["j1", "j2"]

    # Hard-timeout verdict preserves compiled.diffs_by_job[job_id]
    active_w = fork_mod._ActiveSchemataWorker(
        pid=9999, cmd_fd=10, res_fd=11, buf=bytearray(), deadline=time.monotonic() - 1.0, ready=True, in_flight=items[0]
    )
    active_map = {11: active_w}
    to_results: dict[str, Any] = {}
    monkeypatch.setattr(fork_mod, "_close_and_reap_worker", lambda _w, *, force_kill: 9)
    assert fork_mod._reap_expired_schemata_workers(active_map, to_results, compiled.diffs_by_job) is False
    assert to_results["j1"].test_outcome == CrTestOutcome.KILLED
    assert to_results["j1"].diff == "diff-j1"


def test_schemata_last_target_teardown_failure_recycles_and_runs_teardown_outside_alarm(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Verify teardown failure on the only/last target sets recycle=True and post-kill teardown runs after alarm(0)."""
    fork_mod = _load_tool("fuse_test_fork_last_td", "run_mutation_fork.py")
    sch_mod = _load_tool("fuse_test_sch_last_td", "cr_schemata.py")
    eng = tmp_path / "engine"
    pkg = eng / "src" / "td_last_pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod_file = pkg / "flag.py"
    mod_file.write_text("def ok() -> bool:\n    return True\n", encoding="utf-8")
    tests_dir = eng / "tests"
    tests_dir.mkdir(parents=True)
    (tests_dir / "test_flag.py").write_text(
        "import pytest\n"
        "from td_last_pkg import flag\n\n"
        "STATE = []\n\n"
        "@pytest.fixture\n"
        "def dirty_td():\n"
        "    yield\n"
        "    if not flag.ok():\n"
        "        STATE.append('dirty')\n"
        "        raise RuntimeError('last-item teardown failed')\n\n"
        "def test_only(dirty_td) -> None:\n"
        "    assert True\n\n"
        "def test_second() -> None:\n"
        "    assert True\n",
        encoding="utf-8",
    )
    rel = mod_file.relative_to(eng)
    spec = fork_mod.ForkMutationSpec(
        module_path=rel, operator_name="core/ReplaceTrueWithFalse", occurrence=0, operator_args={}
    )
    items = [
        fork_mod.ForkWorkItem(job_id="j_last_td", mutations=(spec,), targets=("tests/test_flag.py::test_only",)),
        fork_mod.ForkWorkItem(job_id="j_never_reused", mutations=(spec,), targets=("tests/test_flag.py::test_second",)),
    ]
    compiled = sch_mod.compile_module_schemata(mod_file, items, engine_root=eng)
    verdicts: dict[str, dict[str, Any]] = {}
    queue = iter(items)
    try:
        fork_mod.run_schemata_worker_loop(
            compiled,
            collect_targets=("tests/test_flag.py",),
            engine_root=eng,
            timeout=15.0,
            next_item_fn=lambda: next(queue, None),
            emit_verdict_fn=lambda v: verdicts.__setitem__(str(v["job_id"]), v),
        )
        assert verdicts["j_last_td"]["test_outcome"] == CrTestOutcome.KILLED.value
        assert verdicts["j_last_td"]["recycle"] is True
        # Loop must break after recycle=True and never run j_never_reused in the dirty worker
        assert "j_never_reused" not in verdicts
    finally:
        for name in [
            k for k in sys.modules if k == "td_last_pkg" or k.startswith("td_last_pkg.") or k.endswith("test_flag")
        ]:
            sys.modules.pop(name, None)

    # Verify post-kill teardown executes AFTER _sigalrm_guard clears alarm(0)
    events: list[str] = []

    class _FakeReport:
        failed = True
        when = "call"
        nodeid = "tests/test_x.py::test_1"
        longreprtext = "boom"

    class _FakeItem:
        def __init__(self, nid: str) -> None:
            self.nodeid = nid

    class _FakeSession:
        shouldfail = False
        shouldstop = False
        testsfailed = 0

    def _fake_alarm(sec: int) -> int:
        events.append(f"alarm:{sec}")
        return 0

    def _fake_protocol(_item: Any, *, log: bool, nextitem: Any) -> list[Any]:
        _ = (log, nextitem)
        events.append("runtestprotocol")
        return [_FakeReport()]

    def _fake_teardown(_sess: Any) -> bool:
        events.append("teardown")
        return False

    monkeypatch.setattr(signal, "SIGALRM", 14, raising=False)
    monkeypatch.setattr(signal, "signal", lambda _s, _h: None)
    monkeypatch.setattr(signal, "alarm", _fake_alarm, raising=False)
    monkeypatch.setattr("_pytest.runner.runtestprotocol", _fake_protocol)
    monkeypatch.setattr(fork_mod, "_teardown_session_cleanly", _fake_teardown)
    verdict, recycle = fork_mod._execute_schemata_mutant(
        _FakeSession(),
        "nonexistent_mod",
        1,
        "d",
        "j_al",
        [_FakeItem("tests/test_x.py::test_1"), _FakeItem("tests/test_x.py::test_2")],
        15,
    )
    assert verdict["killing_test"] == "tests/test_x.py::test_1"
    assert recycle is False
    assert events == ["alarm:15", "runtestprotocol", "alarm:0", "teardown"]


def test_extract_killing_test_preserves_spaces_and_save_kill_history_retries_permission_error(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Verify parametrized node IDs with spaces extract intact and save_kill_history survives Windows PermissionError."""
    sel = _load_tool("fuse_test_cov_spaces_perm", "cr_cov_select.py")

    out_with_err = "FAILED tests/unit/test_foo.py::test_bar[case with spaces] - AssertionError: mismatch\n1 failed\n"
    assert sel._extract_killing_test_from_output(out_with_err) == "tests/unit/test_foo.py::test_bar[case with spaces]"
    out_tb_no = "FAILED tests/unit/test_foo.py::test_bar[case with spaces]\r\n1 failed in 0.1s\r\n"
    assert sel._extract_killing_test_from_output(out_tb_no) == "tests/unit/test_foo.py::test_bar[case with spaces]"

    # Transient PermissionError succeeds on retry
    hist = tmp_path / "kill-history.json"
    orig_replace = Path.replace
    attempts = {"n": 0}

    def _flaky_replace(self: Path, target: Path) -> Path:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise PermissionError("WinError 5 transient")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", _flaky_replace)
    monkeypatch.setattr(sel.time, "sleep", lambda _s: None)
    sel.save_kill_history(hist, {"m|op|0": "tests/unit/test_foo.py::test_bar[case with spaces]"})
    assert attempts["n"] == 3
    assert sel.load_kill_history(hist) == {"m|op|0": "tests/unit/test_foo.py::test_bar[case with spaces]"}

    # Persistent PermissionError does not crash and cleans up temp files
    def _always_denied(self: Path, _target: Path) -> Path:
        raise PermissionError("WinError 5 persistent")

    monkeypatch.setattr(Path, "replace", _always_denied)
    sel.save_kill_history(hist, {"m|op|1": "tests/unit/test_foo.py::test_other"})
    assert list(tmp_path.glob(".kill-hist-*.tmp")) == []


def test_junit_global_and_per_item_timeout_formulas_and_plan_threading(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Verify JUnit-derived global_timeout capping, per-item targeted timeout clamping, and fork-plan threading."""
    sel = _load_tool("fuse_test_cov_timeouts", "cr_cov_select.py")

    # Global timeout formula: empty -> fallback, small -> 5x+15, mid -> 300s cap, huge/single-slow -> safe override
    assert sel.compute_global_timeout([], fallback_timeout=42.3) == 42.3
    assert sel.compute_global_timeout([], fallback_timeout=5.0) == 15.0
    assert sel.compute_global_timeout([0.0, 0.0], fallback_timeout=999.0) == 15.0
    assert sel.compute_global_timeout([0.5, 1.5], fallback_timeout=999.0) == 25.0
    assert sel.compute_global_timeout([10.0] * 10, fallback_timeout=999.0) == 300.0
    assert sel.compute_global_timeout([10.0] * 20, fallback_timeout=999.0) == 300.0
    assert sel.compute_global_timeout([65.0, 5.0], fallback_timeout=999.0) == 340.0

    # load_junit_testcase_times/durations skip corrupt/empty XML and missing/invalid time attributes
    empty_xml = tmp_path / "empty.xml"
    empty_xml.write_text("", encoding="utf-8")
    corrupt_xml = tmp_path / "corrupt.xml"
    corrupt_xml.write_text("<testsuites><testcase", encoding="utf-8")
    assert sel.load_junit_durations(empty_xml) == {}
    assert sel.load_junit_testcase_times(empty_xml) == []
    assert sel.load_junit_durations(corrupt_xml) == {}
    assert sel.load_junit_testcase_times(corrupt_xml) == []
    assert sel.compute_global_timeout(sel.load_junit_testcase_times(corrupt_xml), fallback_timeout=75.0) == 75.0

    junit_xml = tmp_path / "junit.xml"
    junit_xml.write_text(
        "<testsuites><testsuite>"
        '<testcase classname="tests.unit.test_a" name="test_fast" time="0.20"/>'
        '<testcase classname="tests.unit.test_a" name="test_mid[x::y]" time="4.00"/>'
        '<testcase classname="tests.unit.test_a" name="test_slow" time="80.00"/>'
        '<testcase classname="tests.unit.test_a" name="test_no_time"/>'
        '<testcase classname="tests.unit.test_a" name="test_neg" time="-1.0"/>'
        '<testcase classname="tests.unit.test_a" name="test_inf" time="inf"/>'
        '<testcase classname="tests.unit.test_a" name="test_bad" time="bad"/>'
        '<testcase classname="tests.unit.test_a" name="test_nan" time="nan"/>'
        "</testsuite></testsuites>",
        encoding="utf-8",
    )
    times = sel.load_junit_testcase_times(junit_xml)
    assert times == [0.2, 4.0, 80.0]
    assert sel.compute_global_timeout(times, fallback_timeout=999.0) == 415.0

    durations = sel.load_junit_durations(junit_xml)
    for invalid_name in ("test_no_time", "test_neg", "test_inf", "test_bad", "test_nan"):
        assert invalid_name not in durations
        assert (
            sel.compute_item_timeout([f"tests/unit/test_a.py::{invalid_name}"], durations, global_timeout=250.0)
            == 250.0
        )
    # Targeted fast item: 5 * 0.2 + 15 = 16.0s (not 300s!)
    assert sel.compute_item_timeout(["tests/unit/test_a.py::test_fast"], durations, global_timeout=300.0) == 16.0
    # Parametrized with '::' inside bracket + multiple tests: 5 * (0.2 + 4.0) + 15 = 36.0s
    assert (
        sel.compute_item_timeout(
            ["tests/unit/test_a.py::test_fast", "tests/unit/test_a.py::test_mid[x::y]"], durations, global_timeout=300.0
        )
        == 36.0
    )
    # Slow targeted item clamped to global_timeout
    assert sel.compute_item_timeout(["tests/unit/test_a.py::test_slow"], durations, global_timeout=300.0) == 300.0
    # Lower bound floor 15.0s even if global_timeout < 15.0
    assert sel.compute_item_timeout(["tests/unit/test_a.py::test_fast"], durations, global_timeout=10.0) == 15.0
    # Full fallback (None / empty), missing duration, or whole-file collapse -> global_timeout
    assert sel.compute_item_timeout(None, durations, global_timeout=250.0) == 250.0
    assert sel.compute_item_timeout([], durations, global_timeout=250.0) == 250.0
    assert sel.compute_item_timeout(["tests/unit/test_a.py::test_unknown"], durations, global_timeout=250.0) == 250.0
    assert (
        sel.compute_item_timeout(
            ["tests/unit/test_a.py::test_fast"],
            durations,
            global_timeout=250.0,
            resolved_targets=["tests/unit/test_a.py"],
        )
        == 250.0
    )

    # execute_plan threads per-item timeouts into fork executor for targeted items only
    captured: dict[str, Any] = {}

    class _FakeForkMod:
        @staticmethod
        def execute_fork_plan(*_args: Any, **kwargs: Any) -> tuple[int, int]:
            captured.update(kwargs)
            return (1, 1)

    monkeypatch.setattr(os, "fork", lambda: 0, raising=False)
    monkeypatch.setattr(sel, "_load_fork_executor", lambda: _FakeForkMod())
    sel.execute_plan(
        tmp_path / "db.sqlite",
        {"j_tgt": ["tests/unit/test_a.py::test_fast"], "j_fb": None},
        python_exe=sys.executable,
        fallback_tests=["tests/unit/test_a.py"],
        engine_root=_REPO_ROOT / "engine",
        timeout=300.0,
        worker_urls=[],
        executor="fork",
        workers=2,
        durations=durations,
    )
    assert captured["item_timeouts"] == {"j_tgt": 16.0}


def test_per_item_timeout_enforced_in_schemata_and_single_mutant_fork_pools(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Verify per-item alarm_sec, parent deadline, and LPT order in schemata and single-mutant pools."""
    fork_mod = _load_tool("fuse_test_fork_item_to", "run_mutation_fork.py")
    sch_mod = _load_tool("fuse_test_sch_item_to", "cr_schemata.py")

    # (a) Persistent schemata plugin applies per-item SIGALRM seconds rather than global pool timeout
    alarms_seen: list[int] = []

    def _fake_exec_mut(_sess: Any, _m: str, _mid: int, _d: str, jid: str, _t: Any, alarm_sec: int) -> tuple[Any, bool]:
        alarms_seen.append(alarm_sec)
        return (
            {
                "job_id": jid,
                "worker_outcome": WorkerOutcome.NORMAL.value,
                "test_outcome": CrTestOutcome.KILLED.value,
                "killing_test": None,
                "output": "",
                "diff": "",
                "needs_fallback": False,
                "recycle": False,
            },
            False,
        )

    monkeypatch.setattr(fork_mod, "_execute_schemata_mutant", _fake_exec_mut)

    class _Item:
        def __init__(self, nid: str) -> None:
            self.nodeid = nid

    class _Sess:
        testsfailed = 0
        items = (_Item("tests/test_a.py::test_1"),)

    compiled = sch_mod.CompiledSchemata(
        module_name="pkg.mod",
        abs_path=tmp_path / "mod.py",
        is_pkg=False,
        schemata_source="X = 1\n",
        mutant_id_by_job={"j_fast": 1, "j_fb": 2},
        diffs_by_job={"j_fast": "d1", "j_fb": "d2"},
        fallback_job_ids=(),
    )
    q = iter(
        [
            fork_mod.ForkWorkItem(job_id="j_fast", mutations=(), targets=("tests/test_a.py::test_1",), timeout=16.2),
            fork_mod.ForkWorkItem(job_id="j_fb", mutations=(), targets=("tests/test_a.py::test_1",), timeout=None),
        ]
    )
    plugin = fork_mod._SchemataPytestPlugin(
        compiled, alarm_sec=300, next_item_fn=lambda: next(q, None), emit_verdict_fn=lambda _v: None, on_ready_fn=None
    )
    plugin.pytest_runtestloop(_Sess())
    assert alarms_seen == [17, 300]

    # (b) Parent _dispatch_to_idle_workers sends per-item timeout over NDJSON and sets per-item deadline
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(fork_mod, "_write_all", lambda _fd, data: sent.append(json.loads(data.decode("utf-8"))))
    grp = fork_mod._ModuleGroupState(
        compiled=compiled,
        collect_targets=["tests/test_a.py"],
        overlay_dir=tmp_path,
        queue=fork_mod.deque(
            [fork_mod.ForkWorkItem(job_id="j_fast", mutations=(), targets=("tests/test_a.py::test_1",), timeout=16.0)]
        ),
    )
    w = fork_mod._ActiveSchemataWorker(
        pid=101, cmd_fd=5, res_fd=6, buf=bytearray(), deadline=0.0, ready=True, group=grp
    )
    before = time.monotonic()
    fork_mod._dispatch_to_idle_workers({6: w}, default_timeout=300.0, hard_timeout=None)
    assert sent == [{"job_id": "j_fast", "targets": ["tests/test_a.py::test_1"], "timeout": 16.0}]
    assert 19.0 <= (w.deadline - before) <= 23.0

    # (c) Single-mutant fork pool dispatches longest-first with per-item timeout and hard_timeout
    spawn_calls: list[tuple[str, float, float]] = []

    def _fake_spawn(item: Any, **kwargs: Any) -> Any:
        spawn_calls.append((item.job_id, float(kwargs["timeout"]), float(kwargs["hard_timeout"])))
        r_fd, w_fd = os.pipe()
        os.write(
            w_fd, json.dumps({"worker_outcome": "normal", "test_outcome": "killed", "output": "", "diff": ""}).encode()
        )
        os.close(w_fd)
        return fork_mod._ActiveChild(
            pid=200 + len(spawn_calls),
            job_id=item.job_id,
            read_fd=r_fd,
            buf=bytearray(),
            deadline=time.monotonic() + 30.0,
        )

    monkeypatch.setattr(fork_mod, "_spawn_child", _fake_spawn)
    monkeypatch.setattr(fork_mod, "_wait_readable", lambda fds, _t: list(fds))
    monkeypatch.setattr(os, "waitpid", lambda pid, _f: (pid, 0))
    fb_items = [
        fork_mod.ForkWorkItem(job_id="j_fast", mutations=(), targets=("t.py::a",), timeout=16.0),
        fork_mod.ForkWorkItem(job_id="j_fallback", mutations=(), targets=("t.py",), timeout=None),
    ]
    res_map: dict[str, Any] = {}
    fork_mod._run_single_mutant_fork_pool(
        fb_items,
        engine_root=tmp_path,
        timeout=200.0,
        workers=1,
        hard_timeout=None,
        results=res_map,
        killing_tests_out=None,
        pool_overlay_root=tmp_path,
    )
    assert spawn_calls == [("j_fallback", 200.0, 205.0), ("j_fast", 16.0, 21.0)]
    assert set(res_map) == {"j_fast", "j_fallback"}


class _MultiGroupFakeHarness:
    """Minimal multi-module schemata pipe simulator for testing cross-file dispatch and isolated aborts."""

    def __init__(self, fork_mod: Any, *, bad_modules: set[str]) -> None:
        self._fork_mod = fork_mod
        self._bad_modules = bad_modules
        self.spawned_modules: list[str] = []
        self._fd_seq = 9500
        self._buffers: dict[int, bytearray] = {}
        self._closed: set[int] = set()
        self._cmd_to_res: dict[int, int] = {}

    def spawn(self, compiled: Any, **_kw: Any) -> Any:
        self.spawned_modules.append(compiled.module_name)
        self._fd_seq += 2
        cmd_fd, res_fd = self._fd_seq, self._fd_seq + 1
        self._cmd_to_res[cmd_fd] = res_fd
        ok = compiled.module_name not in self._bad_modules
        self._buffers[res_fd] = bytearray((json.dumps({"ready": ok}) + "\n").encode())
        if not ok:
            self._closed.add(res_fd)
        return self._fork_mod._ActiveSchemataWorker(
            pid=self._fd_seq, cmd_fd=cmd_fd, res_fd=res_fd, buf=bytearray(), deadline=time.monotonic() + 10.0
        )

    def write_all(self, fd: int, payload: bytes) -> None:
        jid = json.loads(payload.decode())["job_id"]
        reply = {
            "job_id": jid,
            "worker_outcome": "normal",
            "test_outcome": "killed",
            "killing_test": None,
            "output": "",
            "diff": f"d-{jid}",
            "needs_fallback": False,
            "recycle": False,
        }
        self._buffers[self._cmd_to_res[fd]].extend((json.dumps(reply) + "\n").encode())

    def close_cmd(self, worker: Any) -> None:
        if worker.cmd_fd >= 0:
            res_fd = self._cmd_to_res.get(worker.cmd_fd)
            worker.cmd_fd = -1
            if res_fd is not None:
                self._closed.add(res_fd)

    def drain(self, fd: int, buf: bytearray) -> bool:
        if pending := self._buffers.get(fd):
            buf.extend(pending)
            pending.clear()
        return fd in self._closed

    def attach(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(self._fork_mod, "_spawn_schemata_worker", self.spawn)
        monkeypatch.setattr(self._fork_mod, "_write_all", self.write_all)
        monkeypatch.setattr(self._fork_mod, "_close_worker_cmd", self.close_cmd)
        monkeypatch.setattr(self._fork_mod, "_drain_fd_into", self.drain)
        monkeypatch.setattr(
            self._fork_mod,
            "_wait_readable",
            lambda fds, _t: [f for f in fds if self._buffers.get(f) or f in self._closed],
        )
        monkeypatch.setattr(self._fork_mod, "_close_and_reap_worker", lambda _w, *, force_kill: 0)


def test_schemata_groups_largest_first_cross_file_dispatch_and_isolated_abort(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Verify sort_compiled_groups largest-first, zero idle stalls across file groups, and isolated group aborts."""
    fork_mod = _load_tool("fuse_test_fork_groups", "run_mutation_fork.py")
    sch_mod = _load_tool("fuse_test_sch_groups", "cr_schemata.py")

    def _make_compiled(name: str, jids: list[str]) -> Any:
        return sch_mod.CompiledSchemata(
            module_name=name,
            abs_path=tmp_path / f"{name}.py",
            is_pkg=False,
            schemata_source="X = 1\n",
            mutant_id_by_job={j: i + 1 for i, j in enumerate(jids)},
            diffs_by_job={j: f"d-{j}" for j in jids},
            fallback_job_ids=(),
        )

    c_small = _make_compiled("pkg.small", ["s1"])
    c_big = _make_compiled("pkg.big", ["b1", "b2", "b3"])
    c_bad = _make_compiled("pkg.bad", ["x1"])
    it_small = [fork_mod.ForkWorkItem(job_id="s1", mutations=(), targets=("tests/test_s.py::t1",), timeout=16.0)]
    it_big = [
        fork_mod.ForkWorkItem(job_id="b1", mutations=(), targets=("tests/test_b.py::t1",), timeout=16.0),
        fork_mod.ForkWorkItem(job_id="b2", mutations=(), targets=("tests/test_b.py::t2",), timeout=60.0),
        fork_mod.ForkWorkItem(job_id="b3", mutations=(), targets=("tests/test_b.py::t3",), timeout=None),
    ]
    it_bad = [fork_mod.ForkWorkItem(job_id="x1", mutations=(), targets=("tests/test_x.py::t1",), timeout=16.0)]

    ordered = fork_mod.sort_compiled_groups([(c_small, it_small), (c_big, it_big)], default_timeout=120.0)
    assert [c.module_name for c, _ in ordered] == ["pkg.big", "pkg.small"]
    assert [it.job_id for it in ordered[0][1]] == ["b3", "b2", "b1"]

    harness = _MultiGroupFakeHarness(fork_mod, bad_modules={"pkg.bad"})
    harness.attach(monkeypatch)
    results: dict[str, Any] = {}
    fb = fork_mod._run_schemata_groups_pool(
        [(c_small, it_small), (c_bad, it_bad), (c_big, it_big)],
        engine_root=tmp_path,
        timeout=120.0,
        workers=4,
        hard_timeout=None,
        results=results,
        killing_tests_out=None,
        pool_overlay_root=tmp_path,
    )
    assert harness.spawned_modules[:3] == ["pkg.big", "pkg.big", "pkg.big"]
    assert "pkg.small" in harness.spawned_modules
    assert set(results) == {"b1", "b2", "b3", "s1"}
    assert [it.job_id for it in fb] == ["x1"]


def test_run_mutation_ps1_parallel_prepass_flags_and_junit_global_timeout(tmp_path: Path) -> None:
    """Verify run_mutation.ps1 enables xdist parallel pre-pass for wCount>1 and computes JUnit serial timeout."""
    ps1_path = _REPO_ROOT / "tools/run_mutation.ps1"
    ps1_src = ps1_path.read_text(encoding="utf-8")
    assert "if ($wCount -gt 1)" in ps1_src
    assert '"-n", "auto", "--maxprocesses=$wCount", "--dist=worksteal"' in ps1_src
    assert "Get-JunitGlobalTimeout -JunitPath $junitXml -WallFallbackSec $sw.Elapsed.TotalSeconds" in ps1_src

    small_xml = tmp_path / "small.xml"
    small_xml.write_text(
        '<testsuite><testcase classname="t" name="a" time="1.0"/><testcase classname="t" name="b" time="2.0"/></testsuite>',
        encoding="utf-8",
    )
    capped_xml = tmp_path / "capped.xml"
    capped_xml.write_text(
        "<testsuite>"
        + "".join(f'<testcase classname="t" name="t{i}" time="10.0"/>' for i in range(10))
        + "</testsuite>",
        encoding="utf-8",
    )
    slow_xml = tmp_path / "slow.xml"
    slow_xml.write_text(
        '<testsuite><testcase classname="t" name="t0" time="65.0"/><testcase classname="t" name="t1" time="5.0"/></testsuite>',
        encoding="utf-8",
    )
    ps_script = (
        "$errs = $null\n"
        f"$ast = [System.Management.Automation.Language.Parser]::ParseFile({str(ps1_path)!r}, [ref]$null, [ref]$errs)\n"
        "if ($errs.Count -gt 0) { exit 1 }\n"
        "foreach ($fn in $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)) {\n"
        "    if ($fn.Name -eq 'Get-JunitGlobalTimeout') { Invoke-Expression $fn.Extent.Text }\n"
        "}\n"
        "$out = @(\n"
        f"    (Get-JunitGlobalTimeout -JunitPath {str(small_xml)!r} -WallFallbackSec 0.5),\n"
        f"    (Get-JunitGlobalTimeout -JunitPath {str(capped_xml)!r} -WallFallbackSec 5.0),\n"
        f"    (Get-JunitGlobalTimeout -JunitPath {str(slow_xml)!r} -WallFallbackSec 10.0),\n"
        f"    (Get-JunitGlobalTimeout -JunitPath {str(tmp_path / 'missing.xml')!r} -WallFallbackSec 8.0)\n"
        ")\n"
        "$out | ConvertTo-Json -Compress\n"
    )
    proc = subprocess.run(_pwsh_cmd("-Command", ps_script), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip()) == [30.0, 300.0, 340.0, 55.0]


def test_mutation_child_thread_caps_env_duckdb_and_docker_tmpfs(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Verify mutation child env sets thread caps, conftest caps DuckDB threads cleanly, and Docker mounts /tmp tmpfs."""
    import duckdb

    from fused_engine.storage.store import ProjectStore

    fork_mod = _load_tool("fuse_test_fork_threads", "run_mutation_fork.py")
    for env_key in (
        "FUSE_MUTATION_DUCKDB_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "HYPOTHESIS_PROFILE",
        "FUSE_RESOURCES_DIR",
    ):
        monkeypatch.delenv(env_key, raising=False)
    fork_mod._configure_child_env(_REPO_ROOT / "engine")
    assert os.environ["FUSE_MUTATION_DUCKDB_THREADS"] == "1"
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"

    # Direct duckdb.connect() and ProjectStore.apply_governor_limits() honor FUSE_MUTATION_DUCKDB_THREADS=1
    con = duckdb.connect(":memory:")
    try:
        row = con.execute("SELECT current_setting('threads')").fetchone()
        assert row is not None
        assert int(row[0]) == 1
    finally:
        con.close()

    with ProjectStore(tmp_path / "thr_proj") as st:
        st.initialize_layout("ThrProj")
        scon = st.get_duckdb_connection()
        st.apply_governor_limits(scon)
        row2 = scon.execute("SELECT current_setting('threads')").fetchone()
        assert row2 is not None
        assert int(row2[0]) == 1

    # Invalid/non-positive/non-ASCII-digit FUSE_MUTATION_DUCKDB_THREADS values never crash and disable cap
    from tests import conftest as root_conftest

    monkeypatch.delenv("FUSE_MUTATION_DUCKDB_THREADS", raising=False)
    assert root_conftest._mutation_duckdb_thread_cap() is None
    for raw_bad in ("0", "-1", "bad", "²"):
        monkeypatch.setenv("FUSE_MUTATION_DUCKDB_THREADS", raw_bad)
        assert root_conftest._mutation_duckdb_thread_cap() is None
    bad_con = duckdb.connect(":memory:")
    bad_con.close()

    # Docker runner mounts /tmp in RAM tmpfs and run_mutation.ps1 sets thread caps for parallel pre-pass
    docker_ps1 = (_REPO_ROOT / "tools/run_mutation_docker.ps1").read_text(encoding="utf-8")
    assert '"--tmpfs"' in docker_ps1
    assert '"/tmp:rw,exec,size=4g"' in docker_ps1
    mut_ps1 = (_REPO_ROOT / "tools/run_mutation.ps1").read_text(encoding="utf-8")
    assert '"FUSE_MUTATION_DUCKDB_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"' in mut_ps1
