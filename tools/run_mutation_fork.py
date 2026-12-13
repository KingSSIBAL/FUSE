"""Coverage-guided POSIX os.fork() mutation pool reusing Cosmic Ray AST operators (PR 3.1b)."""

from __future__ import annotations

import difflib
import importlib
import importlib.abc
import importlib.util
import io
import json
import math
import os
import selectors
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
from collections import deque
from contextlib import contextmanager, redirect_stderr, redirect_stdout, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from importlib.machinery import ModuleSpec

    from cosmic_ray.work_item import WorkResult

# Exclude splink/duckdb/pyarrow: importing splink transitively loads duckdb's C++ worker thread pool (unsafe across fork).
FORK_PREIMPORT_MODULES: tuple[str, ...] = ("pytest", "pydantic", "sqlglot", "fastapi", "sqlalchemy", "hypothesis")
FORK_UNSAFE_MODULES: tuple[str, ...] = ("duckdb", "pyarrow")

_MIN_ALARM_SECONDS = 15
_PARENT_TIMEOUT_GRACE_SECONDS = 5.0
_KILL_GRACE_SECONDS = 1.0
_MAX_OUTPUT_CHARS = 8192

_SITECUSTOMIZE_SRC = """\
import importlib.abc
import importlib.util
import json
import sys
from pathlib import Path


class _SubOverlayLoader(importlib.abc.SourceLoader):
    def __init__(self, orig_path: str, data: bytes) -> None:
        self._orig_path = orig_path
        self._data = data

    def get_filename(self, fullname: str) -> str:
        return self._orig_path

    def get_data(self, path: str | bytes) -> bytes:
        return self._data


class _SubOverlayFinder(importlib.abc.MetaPathFinder):
    def __init__(self, entries: dict[str, tuple[str, bytes, bool]]) -> None:
        self._entries = entries

    def find_spec(self, fullname: str, path=None, target=None):
        entry = self._entries.get(fullname)
        if entry is None:
            return None
        orig_path, data, is_pkg = entry
        locs = [str(Path(orig_path).parent)] if is_pkg else None
        return importlib.util.spec_from_file_location(
            fullname, orig_path, loader=_SubOverlayLoader(orig_path, data), submodule_search_locations=locs
        )


def _install() -> None:
    manifest = Path(__file__).resolve().with_name("manifest.json")
    if not manifest.is_file():
        return
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    entries = {
        name: (spec["orig_path"], Path(spec["mut_path"]).read_bytes(), bool(spec["is_pkg"]))
        for name, spec in raw.items()
    }
    sys.dont_write_bytecode = True
    sys.meta_path.insert(0, _SubOverlayFinder(entries))


_install()
"""


class _MutantTimeoutError(BaseException):
    """Unwind in-process pytest execution on SIGALRM even through broad except Exception handlers."""


@dataclass(frozen=True)
class ForkMutationSpec:
    """Plain immutable copy of a Cosmic Ray MutationSpec safe to hold across fork."""

    module_path: Path
    operator_name: str
    occurrence: int
    operator_args: dict[str, Any]


@dataclass(frozen=True)
class ForkWorkItem:
    """Plain immutable copy of a Cosmic Ray WorkItem and its selected pytest targets."""

    job_id: str
    mutations: tuple[ForkMutationSpec, ...]
    targets: tuple[str, ...]


@dataclass
class _ActiveChild:
    """In-flight forked child process tracked by the parent event loop."""

    pid: int
    job_id: str
    read_fd: int
    buf: bytearray
    deadline: float


def assert_fork_safe() -> None:
    """Fail closed if background threads exist or C++ thread-pool modules are loaded before os.fork()."""
    active = threading.active_count()
    if active != 1:
        raise RuntimeError(f"Refusing to os.fork() with {active} active threads; expected 1")
    loaded_unsafe = [name for name in FORK_UNSAFE_MODULES if name in sys.modules]
    if loaded_unsafe:
        raise RuntimeError(f"Refusing to os.fork() with fork-unsafe modules loaded: {', '.join(loaded_unsafe)}")


def preimport_fork_safe_modules() -> None:
    """Pre-import pure-Python/framework modules in parent before forking, asserting single-threaded safety."""
    assert_fork_safe()
    for mod_name in (*FORK_PREIMPORT_MODULES, "cosmic_ray.mutating", "cosmic_ray.plugins"):
        importlib.import_module(mod_name)
    assert_fork_safe()


def compute_alarm_seconds(timeout: float) -> int:
    """Compute integer SIGALRM timeout with a 15-second floor."""
    return max(_MIN_ALARM_SECONDS, math.ceil(timeout))


def _resolve_abs_module_path(module_path: Path, engine_root: Path) -> Path:
    if module_path.is_absolute():
        return module_path.resolve()
    return (engine_root / module_path).resolve()


def module_name_from_path(module_path: Path, engine_root: Path) -> tuple[str, Path, bool]:
    """Resolve (dotted_module_name, abs_path, is_package) relative to engine/src (or engine_root)."""
    abs_path = _resolve_abs_module_path(module_path, engine_root)
    src_root = (engine_root / "src").resolve()
    eng_root = engine_root.resolve()
    if abs_path.is_relative_to(src_root):
        rel = abs_path.relative_to(src_root)
    elif abs_path.is_relative_to(eng_root):
        rel = abs_path.relative_to(eng_root)
    else:
        raise ValueError(f"Module path {abs_path} is outside engine root {eng_root}")
    is_pkg = rel.name == "__init__.py"
    parts = rel.parent.parts if is_pkg else (*rel.parent.parts, rel.stem)
    if not parts:
        raise ValueError(f"Cannot derive dotted module name from {abs_path}")
    return (".".join(parts), abs_path, is_pkg)


def build_mutated_sources(
    mutations: Sequence[ForkMutationSpec], engine_root: Path
) -> tuple[dict[Path, tuple[str, str]], bool]:
    """Apply Cosmic Ray AST operators in memory without modifying files on disk."""
    import cosmic_ray.plugins
    from cosmic_ray.mutating import MutationVisitor
    from cosmic_ray.util import read_python_source

    file_changes: dict[Path, tuple[str, str]] = {}
    for spec in mutations:
        abs_path = _resolve_abs_module_path(spec.module_path, engine_root)
        operator_cls = cosmic_ray.plugins.get_operator(spec.operator_name)
        operator = operator_cls(**spec.operator_args)
        if abs_path in file_changes:
            original_code, current_code = file_changes[abs_path]
        else:
            original_code = read_python_source(abs_path)
            current_code = original_code
        mutated_code = MutationVisitor.mutate_code(current_code, operator, spec.occurrence)
        if mutated_code is None:
            return ({}, False)
        file_changes[abs_path] = (original_code, mutated_code)
    return (file_changes, True)


def make_unified_diff(file_changes: Mapping[Path, tuple[str, str]], engine_root: Path) -> str:
    """Format unified mutation diffs matching Cosmic Ray's output structure."""
    eng_root = engine_root.resolve()
    lines: list[str] = []
    for abs_path, (orig_src, mut_src) in file_changes.items():
        label = abs_path.relative_to(eng_root).as_posix() if abs_path.is_relative_to(eng_root) else str(abs_path)
        lines.append("--- mutation diff ---")
        lines.extend(
            difflib.unified_diff(
                orig_src.split("\n"), mut_src.split("\n"), fromfile=f"a/{label}", tofile=f"b/{label}", lineterm=""
            )
        )
    return "\n".join(lines)


class _OverlayLoader(importlib.abc.SourceLoader):
    """In-memory SourceLoader preserving original __file__ while compiling mutated source bytes."""

    def __init__(self, orig_path: Path, source_bytes: bytes) -> None:
        self._orig_path = orig_path
        self._source_bytes = source_bytes

    def get_filename(self, fullname: str) -> str:
        _ = fullname
        return str(self._orig_path)

    def get_data(self, path: str | bytes) -> bytes:
        _ = path
        return self._source_bytes


class _OverlayFinder(importlib.abc.MetaPathFinder):
    """MetaPathFinder serving mutated modules without touching files on disk or breaking sibling imports."""

    def __init__(self, overrides: Mapping[str, tuple[Path, bytes, bool]]) -> None:
        self._overrides = dict(overrides)

    @property
    def module_names(self) -> tuple[str, ...]:
        return tuple(self._overrides)

    def find_spec(self, fullname: str, path: Sequence[str] | None = None, target: Any = None) -> ModuleSpec | None:
        _ = (path, target)
        entry = self._overrides.get(fullname)
        if entry is None:
            return None
        orig_path, data, is_pkg = entry
        loader = _OverlayLoader(orig_path, data)
        search_locs = [str(orig_path.parent)] if is_pkg else None
        return importlib.util.spec_from_file_location(
            fullname, str(orig_path), loader=loader, submodule_search_locations=search_locs
        )


def _overrides_for_changes(
    file_changes: Mapping[Path, tuple[str, str]], engine_root: Path
) -> dict[str, tuple[Path, bytes, bool]]:
    overrides: dict[str, tuple[Path, bytes, bool]] = {}
    for abs_path, (_, mutated_code) in file_changes.items():
        fullname, resolved, is_pkg = module_name_from_path(abs_path, engine_root)
        overrides[fullname] = (resolved, mutated_code.encode("utf-8"), is_pkg)
    return overrides


def _write_subprocess_overlay_dir(
    overrides: Mapping[str, tuple[Path, bytes, bool]], base_dir: Path | None = None
) -> Path:
    """Write mutated files + stdlib-only sitecustomize.py into a temp dir so test-spawned subprocesses see mutants."""
    overlay_dir = Path(tempfile.mkdtemp(prefix="fuse-fork-ov-", dir=str(base_dir) if base_dir is not None else None))
    manifest: dict[str, dict[str, Any]] = {}
    for idx, (fullname, (orig_path, data, is_pkg)) in enumerate(overrides.items()):
        mut_file = overlay_dir / f"mut_{idx}.py"
        mut_file.write_bytes(data)
        manifest[fullname] = {"orig_path": str(orig_path), "mut_path": str(mut_file), "is_pkg": is_pkg}
    (overlay_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (overlay_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE_SRC, encoding="utf-8")
    return overlay_dir


def install_mutation_overlay(
    file_changes: Mapping[Path, tuple[str, str]], engine_root: Path
) -> tuple[_OverlayFinder, list[str]]:
    """Prepend an in-memory overlay MetaPathFinder and evict any cached entries for mutated modules."""
    sys.dont_write_bytecode = True
    overrides = _overrides_for_changes(file_changes, engine_root)
    evicted: list[str] = []
    for mod_name in list(sys.modules):
        if any(mod_name == target or mod_name.startswith(f"{target}.") for target in overrides):
            sys.modules.pop(mod_name, None)
            evicted.append(mod_name)
    finder = _OverlayFinder(overrides)
    sys.meta_path.insert(0, finder)
    importlib.invalidate_caches()
    return (finder, evicted)


def _remove_overlay(finder: _OverlayFinder, evicted_names: Sequence[str]) -> None:
    with suppress(ValueError):
        sys.meta_path.remove(finder)
    for mod_name in (*evicted_names, *finder.module_names):
        sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()


@contextmanager
def _active_mutation_overlay(
    file_changes: Mapping[Path, tuple[str, str]], engine_root: Path, overlay_base_dir: Path | None
) -> Iterator[Path]:
    overrides = _overrides_for_changes(file_changes, engine_root)
    overlay_dir = _write_subprocess_overlay_dir(overrides, base_dir=overlay_base_dir)
    basetemp = overlay_dir / "pytest-tmp"
    prev_pypath = os.environ.get("PYTHONPATH")
    pypath_entries = [str(overlay_dir), str((engine_root / "src").resolve()), str(engine_root.resolve())]
    if prev_pypath:
        pypath_entries.extend(p for p in prev_pypath.split(os.pathsep) if p and p not in pypath_entries)
    os.environ["PYTHONPATH"] = os.pathsep.join(pypath_entries)
    finder, evicted = install_mutation_overlay(file_changes, engine_root)
    try:
        yield basetemp
    finally:
        if prev_pypath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = prev_pypath
        shutil.rmtree(overlay_dir, ignore_errors=True)
        _remove_overlay(finder, evicted)


def _configure_child_env(engine_root: Path) -> None:
    for path_str in (str((engine_root / "src").resolve()), str(engine_root.resolve())):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    os.environ.setdefault("HYPOTHESIS_PROFILE", "mutate")
    resources_dir = engine_root.parent / "resources"
    if resources_dir.is_dir():
        os.environ.setdefault("FUSE_RESOURCES_DIR", str(resources_dir.resolve()))


def _exit_code_from_system_exit(exc: SystemExit) -> int:
    if exc.code is None:
        return 0
    return exc.code if isinstance(exc.code, int) else 1


def _run_pytest_with_alarm(argv: list[str], alarm_sec: int, runner: Callable[[list[str]], int]) -> tuple[int, str]:
    sigalrm = getattr(signal, "SIGALRM", None)
    alarm_fn = getattr(signal, "alarm", None)
    prev_handler: Any = None
    if sigalrm is not None and alarm_fn is not None:

        def _on_alarm(_signum: int, _frame: Any) -> None:
            raise _MutantTimeoutError

        prev_handler = signal.signal(sigalrm, _on_alarm)
        alarm_fn(alarm_sec)
    buf = io.StringIO()
    try:
        with redirect_stdout(buf), redirect_stderr(buf):
            try:
                rc = int(runner(argv))
            except SystemExit as exc:
                rc = _exit_code_from_system_exit(exc)
    finally:
        if sigalrm is not None and alarm_fn is not None:
            alarm_fn(0)
            signal.signal(sigalrm, prev_handler)
    return (rc, buf.getvalue()[-_MAX_OUTPUT_CHARS:])


def run_mutant_in_process(
    item: ForkWorkItem,
    *,
    engine_root: Path,
    timeout: float,
    pytest_runner: Callable[[list[str]], int] | None = None,
    overlay_base_dir: Path | None = None,
) -> dict[str, str | None]:
    """Mutate modules in memory + temp sitecustomize overlay, run pytest under SIGALRM, and return a JSON verdict."""
    from cosmic_ray.work_item import TestOutcome, WorkerOutcome

    prev_cwd = Path.cwd()
    diff = ""
    try:
        file_changes, applied = build_mutated_sources(item.mutations, engine_root)
        if not applied:
            return {"worker_outcome": WorkerOutcome.NO_TEST.value, "test_outcome": None, "output": "", "diff": ""}
        diff = make_unified_diff(file_changes, engine_root)
        _configure_child_env(engine_root)
        with _active_mutation_overlay(file_changes, engine_root, overlay_base_dir) as basetemp:
            target_cwd = engine_root.resolve()
            if prev_cwd.resolve() != target_cwd:
                os.chdir(target_cwd)
            runner = pytest_runner if pytest_runner is not None else importlib.import_module("pytest").main
            argv = [
                "-o",
                "addopts=",
                "--import-mode=importlib",
                "-p",
                "no:cov",
                "-p",
                "no:cacheprovider",
                f"--basetemp={basetemp}",
                "-x",
                "-q",
                "--tb=no",
                *item.targets,
            ]
            rc, output = _run_pytest_with_alarm(argv, compute_alarm_seconds(timeout), runner)
        outcome = TestOutcome.SURVIVED if rc == 0 else TestOutcome.KILLED
        return {
            "worker_outcome": WorkerOutcome.NORMAL.value,
            "test_outcome": outcome.value,
            "output": output,
            "diff": diff,
        }
    except _MutantTimeoutError:
        return {
            "worker_outcome": WorkerOutcome.NORMAL.value,
            "test_outcome": TestOutcome.KILLED.value,
            "output": "timeout",
            "diff": diff,
        }
    except Exception:
        return {
            "worker_outcome": WorkerOutcome.EXCEPTION.value,
            "test_outcome": TestOutcome.INCOMPETENT.value,
            "output": traceback.format_exc(),
            "diff": diff,
        }
    finally:
        if Path.cwd().resolve() != prev_cwd.resolve():
            os.chdir(prev_cwd)


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("short write on child verdict pipe")
        view = view[written:]


def parse_child_verdict(raw: bytes, *, wait_status: int, timed_out: bool) -> WorkResult:
    """Convert raw child pipe bytes and wait status into a Cosmic Ray WorkResult."""
    from cosmic_ray.work_item import TestOutcome, WorkerOutcome, WorkResult

    if timed_out:
        return WorkResult(
            worker_outcome=WorkerOutcome.NORMAL, test_outcome=TestOutcome.KILLED, output="timeout", diff=""
        )
    if not raw:
        return WorkResult(
            worker_outcome=WorkerOutcome.ABNORMAL,
            output=f"forked child exited abnormally without verdict (wait_status={wait_status})",
        )
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        if not isinstance(parsed, dict):
            raise TypeError("verdict payload must be a JSON object")
        w_out = WorkerOutcome(str(parsed["worker_outcome"]))
        raw_t = parsed.get("test_outcome")
        t_out = TestOutcome(str(raw_t)) if raw_t is not None else None
        return WorkResult(
            worker_outcome=w_out,
            test_outcome=t_out,
            output=str(parsed.get("output") or ""),
            diff=str(parsed.get("diff") or ""),
        )
    except (ValueError, KeyError, TypeError) as exc:
        return WorkResult(
            worker_outcome=WorkerOutcome.ABNORMAL, output=f"malformed child verdict ({exc}; wait_status={wait_status})"
        )


def _signal_process_group(pid: int, sig: int) -> None:
    killpg_fn = getattr(os, "killpg", None)
    if killpg_fn is not None:
        try:
            killpg_fn(pid, sig)
            return
        except OSError:
            pass
    with suppress(OSError):
        os.kill(pid, sig)


def _terminate_child(pid: int, *, grace_seconds: float = _KILL_GRACE_SECONDS) -> int:
    wnohang = int(getattr(os, "WNOHANG", 1))
    sigkill = int(getattr(signal, "SIGKILL", signal.SIGTERM))
    _signal_process_group(pid, int(signal.SIGTERM))
    deadline = time.monotonic() + max(0.0, grace_seconds)
    while time.monotonic() < deadline:
        try:
            reaped_pid, status = os.waitpid(pid, wnohang)
        except ChildProcessError:
            return 0
        if reaped_pid == pid:
            return status
        time.sleep(0.05)
    _signal_process_group(pid, sigkill)
    try:
        _, status = os.waitpid(pid, 0)
    except ChildProcessError:
        return 0
    return status


def _child_entry(
    item: ForkWorkItem,
    *,
    engine_root: Path,
    timeout: float,
    write_fd: int,
    close_fds: Sequence[int],
    overlay_base_dir: Path | None = None,
) -> NoReturn:
    for fd in close_fds:
        with suppress(OSError):
            os.close(fd)
    setpgrp_fn = getattr(os, "setpgrp", None)
    if setpgrp_fn is not None:
        with suppress(OSError):
            setpgrp_fn()
    exit_code = 0
    try:
        verdict = run_mutant_in_process(
            item, engine_root=engine_root, timeout=timeout, overlay_base_dir=overlay_base_dir
        )
        payload = json.dumps(verdict, separators=(",", ":")).encode("utf-8")
        _write_all(write_fd, payload)
    except BaseException:
        exit_code = 1
    finally:
        with suppress(OSError):
            os.close(write_fd)
    os._exit(exit_code)


def _spawn_child(
    item: ForkWorkItem,
    *,
    engine_root: Path,
    timeout: float,
    hard_timeout: float,
    other_read_fds: Sequence[int],
    overlay_base_dir: Path | None = None,
) -> _ActiveChild:
    fork_fn = getattr(os, "fork", None)
    if fork_fn is None:
        raise RuntimeError("Fork executor requires POSIX os.fork()")
    assert_fork_safe()
    sys.stdout.flush()
    sys.stderr.flush()
    read_fd, write_fd = os.pipe()
    try:
        pid = int(fork_fn())
    except BaseException:
        with suppress(OSError):
            os.close(read_fd)
        with suppress(OSError):
            os.close(write_fd)
        raise
    if pid == 0:
        _child_entry(
            item,
            engine_root=engine_root,
            timeout=timeout,
            write_fd=write_fd,
            close_fds=(read_fd, *other_read_fds),
            overlay_base_dir=overlay_base_dir,
        )
    with suppress(OSError):
        os.close(write_fd)
    set_blocking = getattr(os, "set_blocking", None)
    if set_blocking is not None:
        with suppress(OSError):
            set_blocking(read_fd, False)
    return _ActiveChild(
        pid=pid, job_id=item.job_id, read_fd=read_fd, buf=bytearray(), deadline=time.monotonic() + hard_timeout
    )


def _wait_readable(read_fds: Sequence[int], timeout: float) -> list[int]:
    if not read_fds:
        return []
    with selectors.DefaultSelector() as sel:
        for fd in read_fds:
            sel.register(fd, selectors.EVENT_READ)
        return [key.fd for key, _ in sel.select(timeout=max(0.0, timeout))]


def _drain_child_fd(child: _ActiveChild) -> bool:
    """Read available bytes from child's non-blocking pipe; return True on EOF."""
    while True:
        try:
            chunk = os.read(child.read_fd, 65536)
        except BlockingIOError:
            return False
        except OSError:
            return True
        if not chunk:
            return True
        child.buf.extend(chunk)


def _reap_finished_child(child: _ActiveChild) -> WorkResult:
    with suppress(OSError):
        os.close(child.read_fd)
    try:
        _, status = os.waitpid(child.pid, 0)
    except ChildProcessError:
        status = 0
    return parse_child_verdict(bytes(child.buf), wait_status=status, timed_out=False)


def _reap_expired_children(active: dict[int, _ActiveChild], results: dict[str, WorkResult], now: float) -> None:
    expired = [child for child in active.values() if now >= child.deadline]
    for child in expired:
        active.pop(child.read_fd, None)
        with suppress(OSError):
            os.close(child.read_fd)
        status = _terminate_child(child.pid)
        results[child.job_id] = parse_child_verdict(b"", wait_status=status, timed_out=True)


def run_fork_pool(
    items: Sequence[ForkWorkItem], *, engine_root: Path, timeout: float, workers: int, hard_timeout: float | None = None
) -> dict[str, WorkResult]:
    """Execute ForkWorkItems across up to `workers` concurrent os.fork() children."""
    if getattr(os, "fork", None) is None:
        raise RuntimeError("Fork executor requires POSIX os.fork()")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    effective_hard_timeout = (
        hard_timeout
        if hard_timeout is not None
        else float(compute_alarm_seconds(timeout)) + _PARENT_TIMEOUT_GRACE_SECONDS
    )
    queue: deque[ForkWorkItem] = deque(items)
    active: dict[int, _ActiveChild] = {}
    results: dict[str, WorkResult] = {}
    pool_overlay_root = Path(tempfile.mkdtemp(prefix="fuse-fork-pool-"))
    try:
        while queue or active:
            while queue and len(active) < workers:
                child = _spawn_child(
                    queue.popleft(),
                    engine_root=engine_root,
                    timeout=timeout,
                    hard_timeout=effective_hard_timeout,
                    other_read_fds=tuple(active.keys()),
                    overlay_base_dir=pool_overlay_root,
                )
                active[child.read_fd] = child
            wait_s = min(0.25, max(0.0, min(c.deadline for c in active.values()) - time.monotonic()))
            for fd in _wait_readable(tuple(active.keys()), wait_s):
                ready_child = active.get(fd)
                if ready_child is not None and _drain_child_fd(ready_child):
                    active.pop(fd, None)
                    results[ready_child.job_id] = _reap_finished_child(ready_child)
            _reap_expired_children(active, results, time.monotonic())
    finally:
        for child in list(active.values()):
            with suppress(OSError):
                os.close(child.read_fd)
            _terminate_child(child.pid)
        shutil.rmtree(pool_overlay_root, ignore_errors=True)
    return results


def load_pending_fork_items(
    db_path: Path,
    plan: Mapping[str, list[str] | None],
    *,
    fallback_tests: Sequence[str],
    engine_root: Path,
    resolve_targets_fn: Callable[[list[str] | None, Sequence[str], Path], tuple[list[str], bool]],
) -> tuple[list[ForkWorkItem], int, int]:
    """Read pending Cosmic Ray work items into plain structs and close WorkDB before forking."""
    from cosmic_ray.work_db import WorkDB, use_db

    fork_items: list[ForkWorkItem] = []
    targeted_cnt = 0
    fallback_cnt = 0
    with use_db(db_path, WorkDB.Mode.open) as work_db:
        for item in work_db.pending_work_items:
            targets, is_targeted = resolve_targets_fn(plan.get(item.job_id), fallback_tests, engine_root)
            if is_targeted:
                targeted_cnt += 1
            else:
                fallback_cnt += 1
            specs = tuple(
                ForkMutationSpec(
                    module_path=Path(spec.module_path),
                    operator_name=str(spec.operator_name),
                    occurrence=int(spec.occurrence),
                    operator_args=dict(getattr(spec, "operator_args", None) or {}),
                )
                for spec in item.mutations
            )
            fork_items.append(ForkWorkItem(job_id=str(item.job_id), mutations=specs, targets=tuple(targets)))
    return (fork_items, targeted_cnt, fallback_cnt)


def execute_fork_plan(
    db_path: Path,
    plan: Mapping[str, list[str] | None],
    *,
    fallback_tests: Sequence[str],
    engine_root: Path,
    timeout: float,
    workers: int,
    resolve_targets_fn: Callable[[list[str] | None, Sequence[str], Path], tuple[list[str], bool]],
) -> tuple[int, int]:
    """Snapshot pending items, close SQLite, pre-import, run fork pool, and persist WorkResults."""
    from cosmic_ray.work_db import WorkDB, use_db

    items, targeted_cnt, fallback_cnt = load_pending_fork_items(
        db_path, plan, fallback_tests=fallback_tests, engine_root=engine_root, resolve_targets_fn=resolve_targets_fn
    )
    if not items:
        return (0, 0)
    preimport_fork_safe_modules()
    results = run_fork_pool(items, engine_root=engine_root, timeout=timeout, workers=workers)
    with use_db(db_path, WorkDB.Mode.open) as work_db:
        for item in items:
            if (res := results.get(item.job_id)) is not None:
                work_db.set_result(item.job_id, res)
    return (targeted_cnt, fallback_cnt)
