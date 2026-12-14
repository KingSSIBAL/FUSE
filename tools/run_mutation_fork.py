"""Coverage-guided POSIX os.fork() mutation pool with mutant schemata and Cosmic Ray AST operators."""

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
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from importlib.machinery import ModuleSpec

    from cosmic_ray.work_item import WorkResult

# Exclude splink/duckdb/pyarrow: importing splink transitively loads duckdb's C++ worker thread pool (unsafe across fork).
FORK_PREIMPORT_MODULES: tuple[str, ...] = ("pytest", "pydantic", "sqlglot", "fastapi", "sqlalchemy", "hypothesis")
FORK_UNSAFE_MODULES: tuple[str, ...] = ("duckdb", "pyarrow")

_MIN_ALARM_SECONDS = 15
_PARENT_TIMEOUT_GRACE_SECONDS = 5.0
_STARTUP_TIMEOUT_FLOOR_SECONDS = 60.0
_SHUTDOWN_GRACE_SECONDS = 10.0
_KILL_GRACE_SECONDS = 1.0
_MAX_OUTPUT_CHARS = 8192
_SCHEMATA_ENV_VAR = "_FUSE_MUTANT_ID"
_SCHEMATA_SETTER = "_fuse_set_mutant_id"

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
    timeout: float | None = None


@dataclass
class _ActiveChild:
    """In-flight single-mutant forked child process tracked by the parent event loop."""

    pid: int
    job_id: str
    read_fd: int
    buf: bytearray
    deadline: float


@dataclass
class _ModuleGroupState:
    """Per-module schemata queue and overlay state inside a multi-module warm worker pool."""

    compiled: Any
    collect_targets: list[str]
    overlay_dir: Path
    queue: deque[ForkWorkItem]
    aborted: bool = False


@dataclass
class _ActiveSchemataWorker:
    """Persistent warm forked child executing multiple schemata mutants over NDJSON pipes."""

    pid: int
    cmd_fd: int
    res_fd: int
    buf: bytearray
    deadline: float
    ready: bool = False
    in_flight: ForkWorkItem | None = None
    shutdown_requested: bool = False
    group: _ModuleGroupState | None = None


class _KillTrackerPlugin:
    """Capture the first failing pytest node ID during single-mutant execution."""

    def __init__(self) -> None:
        self.killing_test: str | None = None

    def pytest_runtest_logreport(self, report: Any) -> None:
        if report.failed and self.killing_test is None:
            self.killing_test = str(report.nodeid)


class _CollectedSessionIndex:
    """Fast lookup index mapping node IDs, file paths, and parametrized bases to collected pytest items."""

    def __init__(self, session_items: Sequence[Any]) -> None:
        self._items = tuple(session_items)
        self._by_nodeid: dict[str, Any] = {}
        self._by_file: dict[str, list[Any]] = {}
        self._by_base: dict[str, list[Any]] = {}
        for item in session_items:
            nid = str(item.nodeid)
            self._by_nodeid[nid] = item
            file_part, sep, _ = nid.partition("::")
            self._by_file.setdefault(file_part, []).append(item)
            if sep:
                self._index_node_prefixes(nid, item)

    def _index_node_prefixes(self, nid: str, item: Any) -> None:
        base_no_param = nid.split("[", 1)[0]
        if base_no_param != nid:
            self._by_base.setdefault(base_no_param, []).append(item)
        parts = base_no_param.split("::")
        for depth in range(2, len(parts)):
            self._by_base.setdefault("::".join(parts[:depth]), []).append(item)

    def _match_target(self, target: str) -> list[Any]:
        norm = target.replace("\\", "/")
        if (exact := self._by_nodeid.get(norm)) is not None:
            return [exact]
        if "::" not in norm:
            if file_hits := self._by_file.get(norm):
                return file_hits
            prefix = f"{norm.rstrip('/')}/"
            return [it for it in self._items if str(it.nodeid).startswith(prefix)]
        return self._by_base.get(norm, [])

    def resolve(self, targets: Sequence[str]) -> list[Any] | None:
        resolved: list[Any] = []
        seen_ids: set[int] = set()
        for target in targets:
            matched = self._match_target(target)
            if not matched:
                return None
            for item in matched:
                ident = id(item)
                if ident not in seen_ids:
                    seen_ids.add(ident)
                    resolved.append(item)
        return resolved or None


def resolve_session_items(session_items: Sequence[Any], targets: Sequence[str]) -> list[Any] | None:
    """Resolve ordered pytest target node IDs or file prefixes against collected session items."""
    return _CollectedSessionIndex(session_items).resolve(targets)


def _load_sibling_tool(mod_name: str, filename: str) -> Any:
    if (existing := sys.modules.get(mod_name)) is not None:
        return existing
    tool_path = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location(mod_name, tool_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load sibling tool from {tool_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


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


def _effective_item_timeout(item: ForkWorkItem, default_timeout: float) -> float:
    return item.timeout if item.timeout is not None else default_timeout


def _effective_hard_timeout(item_timeout: float, hard_timeout: float | None) -> float:
    if hard_timeout is not None:
        return hard_timeout
    return float(compute_alarm_seconds(item_timeout)) + _PARENT_TIMEOUT_GRACE_SECONDS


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


def _install_overrides(overrides: Mapping[str, tuple[Path, bytes, bool]]) -> tuple[_OverlayFinder, list[str]]:
    sys.dont_write_bytecode = True
    evicted: list[str] = []
    for mod_name in list(sys.modules):
        if any(mod_name == target or mod_name.startswith(f"{target}.") for target in overrides):
            sys.modules.pop(mod_name, None)
            evicted.append(mod_name)
    finder = _OverlayFinder(overrides)
    sys.meta_path.insert(0, finder)
    importlib.invalidate_caches()
    return (finder, evicted)


def install_mutation_overlay(
    file_changes: Mapping[Path, tuple[str, str]], engine_root: Path
) -> tuple[_OverlayFinder, list[str]]:
    """Prepend an in-memory overlay MetaPathFinder and evict any cached entries for mutated modules."""
    return _install_overrides(_overrides_for_changes(file_changes, engine_root))


def _remove_overlay(finder: _OverlayFinder, evicted_names: Sequence[str]) -> None:
    with suppress(ValueError):
        sys.meta_path.remove(finder)
    for mod_name in (*evicted_names, *finder.module_names):
        sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()


@contextmanager
def _prepend_pythonpath(overlay_dir: Path | None, engine_root: Path) -> Iterator[None]:
    prev_pypath = os.environ.get("PYTHONPATH")
    pypath_entries: list[str] = []
    if overlay_dir is not None:
        pypath_entries.append(str(overlay_dir))
    pypath_entries.extend([str((engine_root / "src").resolve()), str(engine_root.resolve())])
    if prev_pypath:
        pypath_entries.extend(p for p in prev_pypath.split(os.pathsep) if p and p not in pypath_entries)
    os.environ["PYTHONPATH"] = os.pathsep.join(pypath_entries)
    try:
        yield
    finally:
        if prev_pypath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = prev_pypath


@contextmanager
def _active_mutation_overlay(
    file_changes: Mapping[Path, tuple[str, str]], engine_root: Path, overlay_base_dir: Path | None
) -> Iterator[Path]:
    overrides = _overrides_for_changes(file_changes, engine_root)
    overlay_dir = _write_subprocess_overlay_dir(overrides, base_dir=overlay_base_dir)
    basetemp = overlay_dir / "pytest-tmp"
    finder, evicted = _install_overrides(overrides)
    try:
        with _prepend_pythonpath(overlay_dir, engine_root):
            yield basetemp
    finally:
        shutil.rmtree(overlay_dir, ignore_errors=True)
        _remove_overlay(finder, evicted)


def _configure_child_env(engine_root: Path) -> None:
    for path_str in (str((engine_root / "src").resolve()), str(engine_root.resolve())):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    os.environ.setdefault("HYPOTHESIS_PROFILE", "mutate")
    os.environ.setdefault("FUSE_MUTATION_DUCKDB_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    resources_dir = engine_root.parent / "resources"
    if resources_dir.is_dir():
        os.environ.setdefault("FUSE_RESOURCES_DIR", str(resources_dir.resolve()))


def _exit_code_from_system_exit(exc: SystemExit) -> int:
    if exc.code is None:
        return 0
    return exc.code if isinstance(exc.code, int) else 1


@contextmanager
def _sigalrm_guard(alarm_sec: int) -> Iterator[None]:
    sigalrm = getattr(signal, "SIGALRM", None)
    alarm_fn = getattr(signal, "alarm", None)
    prev_handler: Any = None
    if sigalrm is not None and alarm_fn is not None:

        def _on_alarm(_signum: int, _frame: Any) -> None:
            raise _MutantTimeoutError

        prev_handler = signal.signal(sigalrm, _on_alarm)
        alarm_fn(alarm_sec)
    try:
        yield
    finally:
        if sigalrm is not None and alarm_fn is not None:
            alarm_fn(0)
            signal.signal(sigalrm, prev_handler)


def _run_pytest_with_alarm(argv: list[str], alarm_sec: int, runner: Callable[[list[str]], int]) -> tuple[int, str]:
    buf = io.StringIO()
    with _sigalrm_guard(alarm_sec), redirect_stdout(buf), redirect_stderr(buf):
        try:
            rc = int(runner(argv))
        except SystemExit as exc:
            rc = _exit_code_from_system_exit(exc)
    return (rc, buf.getvalue()[-_MAX_OUTPUT_CHARS:])


def _verdict_for_pytest_rc(
    rc: int, tracker: _KillTrackerPlugin | None, output: str, diff: str
) -> dict[str, str | None]:
    from cosmic_ray.work_item import TestOutcome, WorkerOutcome

    if rc == 0:
        w_out, t_out = WorkerOutcome.NORMAL, TestOutcome.SURVIVED
    elif rc in (1, 2):
        w_out, t_out = WorkerOutcome.NORMAL, TestOutcome.KILLED
    else:
        w_out, t_out = WorkerOutcome.ABNORMAL, TestOutcome.INCOMPETENT
    killer = tracker.killing_test if (tracker is not None and t_out == TestOutcome.KILLED) else None
    return {
        "worker_outcome": w_out.value,
        "test_outcome": t_out.value,
        "killing_test": killer,
        "output": output,
        "diff": diff,
    }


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
            return {
                "worker_outcome": WorkerOutcome.NO_TEST.value,
                "test_outcome": None,
                "killing_test": None,
                "output": "",
                "diff": "",
            }
        diff = make_unified_diff(file_changes, engine_root)
        _configure_child_env(engine_root)
        tracker: _KillTrackerPlugin | None = None
        with _active_mutation_overlay(file_changes, engine_root, overlay_base_dir) as basetemp:
            target_cwd = engine_root.resolve()
            if prev_cwd.resolve() != target_cwd:
                os.chdir(target_cwd)
            if pytest_runner is not None:
                runner = pytest_runner
            else:
                pytest_mod = importlib.import_module("pytest")
                tracker = _KillTrackerPlugin()

                def runner(args: list[str]) -> int:
                    return int(pytest_mod.main(args, plugins=[tracker]))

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
            rc, output = _run_pytest_with_alarm(
                argv, compute_alarm_seconds(_effective_item_timeout(item, timeout)), runner
            )
        return _verdict_for_pytest_rc(rc, tracker, output, diff)
    except _MutantTimeoutError:
        return {
            "worker_outcome": WorkerOutcome.NORMAL.value,
            "test_outcome": TestOutcome.KILLED.value,
            "killing_test": None,
            "output": "timeout",
            "diff": diff,
        }
    except Exception:
        return {
            "worker_outcome": WorkerOutcome.EXCEPTION.value,
            "test_outcome": TestOutcome.INCOMPETENT.value,
            "killing_test": None,
            "output": traceback.format_exc(),
            "diff": diff,
        }
    finally:
        if Path.cwd().resolve() != prev_cwd.resolve():
            os.chdir(prev_cwd)


def _clear_callable_cache(obj: Any) -> bool:
    failed = False
    for candidate in (obj, getattr(obj, "__func__", None)):
        clear_fn = getattr(candidate, "cache_clear", None)
        if callable(clear_fn):
            try:
                clear_fn()
            except Exception:
                failed = True
    return failed


def _clear_module_lru_caches(mod: Any) -> bool:
    mod_dict = getattr(mod, "__dict__", None)
    if not isinstance(mod_dict, dict):
        return False
    mod_name = getattr(mod, "__name__", None)
    failed = False
    for val in tuple(mod_dict.values()):
        failed = _clear_callable_cache(val) or failed
        if isinstance(val, type) and getattr(val, "__module__", None) == mod_name:
            for attr in tuple(vars(val).values()):
                failed = _clear_callable_cache(attr) or failed
    return failed


def _clear_all_lru_caches(module_name: str) -> bool:
    failed = False
    for name, mod in list(sys.modules.items()):
        if name == "fused_engine" or name.startswith("fused_engine.") or name == module_name:
            failed = _clear_module_lru_caches(mod) or failed
    return failed


def _clear_locked_collection(mod: Any, attr: str, lock_attr: str) -> bool:
    col = getattr(mod, attr, None)
    if col is not None and callable(getattr(col, "clear", None)):
        lock = getattr(mod, lock_attr, None)
        with lock if lock is not None else nullcontext():
            col.clear()
    return False


def _reset_cache_mod(mod: Any) -> bool:
    if callable(inv := getattr(mod, "invalidate_cache_sync", None)):
        inv()
    lock = getattr(mod, "_LOCK", None)
    with lock if lock is not None else nullcontext():
        for attr in ("_CACHE", "_NS_GEN"):
            if (col := getattr(mod, attr, None)) is not None and callable(getattr(col, "clear", None)):
                col.clear()
        if hasattr(mod, "_GEN"):
            mod._GEN = 0
    return False


def _reset_events_mod(mod: Any) -> bool:
    if (bus := getattr(mod, "event_bus", None)) is not None:
        if callable(reset_fn := getattr(bus, "reset", None)):
            reset_fn()
        if callable(set_proj := getattr(bus, "set_active_project", None)):
            set_proj(None, clear_buffer=True)
    return False


def _job_manager_has_active_state(mgr: Any) -> bool:
    worker_thread = getattr(mgr, "_worker_thread", None)
    if worker_thread is not None and worker_thread.is_alive():
        return True
    return any(bool(getattr(mgr, attr, None)) for attr in ("_job_stores", "_pending_ids", "_active_ctx"))


def _reset_job_manager_mod(mod: Any) -> bool:
    if (mgr := getattr(mod, "job_manager", None)) is None:
        return False
    if _job_manager_has_active_state(mgr) and callable(shutdown_fn := getattr(mgr, "shutdown", None)):
        shutdown_fn(permanent=False)
    if callable(reset_fn := getattr(mgr, "reset", None)):
        reset_fn()
    worker_thread = getattr(mgr, "_worker_thread", None)
    return bool(worker_thread is not None and worker_thread.is_alive())


def _reset_libraries_mod(mod: Any) -> bool:
    lock = getattr(mod, "_G_FAC_LOCK", None)
    with lock if lock is not None else nullcontext():
        fac = getattr(mod, "_G_FAC", None)
        if hasattr(mod, "_G_FAC"):
            mod._G_FAC = None
    if fac is not None:
        kw = getattr(fac, "kw", None)
        bind = kw.get("bind") if isinstance(kw, Mapping) else getattr(fac, "bind", None)
        if bind is not None and callable(getattr(bind, "dispose", None)):
            bind.dispose()
    return False


def _has_leaked_process_locks(mod: Any) -> bool:
    locks = getattr(mod, "_PROCESS_LOCKS", None)
    if locks is None:
        return False
    guard = getattr(mod, "_PROCESS_LOCKS_GUARD", None)
    with guard if guard is not None else nullcontext():
        return bool(locks)


def _call_if_present(mod: Any, attr: str, *args: Any) -> bool:
    if callable(fn := getattr(mod, attr, None)):
        fn(*args)
    return False


_ENGINE_STATE_RESETS: tuple[tuple[str, Callable[[Any], bool]], ...] = (
    ("fused_engine.cache", _reset_cache_mod),
    ("fused_engine.jobs.context", lambda m: _clear_locked_collection(m, "_SQL_TRACE_BUFFER", "_SQL_TRACE_LOCK")),
    (
        "fused_engine.api.routers.dashboard_holdout_context.labels",
        lambda m: _clear_locked_collection(m, "_HOLDOUT_SCORED_CACHE", "_HOLDOUT_CACHE_LOCK"),
    ),
    (
        "fused_engine.api.routers.predict.preflight",
        lambda m: _clear_locked_collection(m, "_ACTIVE_PREFLIGHT_CURSORS", "_PREFLIGHT_LOCK"),
    ),
    ("fused_engine.logging", lambda m: _call_if_present(m, "clear_context_vars")),
    ("fused_engine.api.deps", lambda m: _call_if_present(m, "set_active_store", None)),
    ("fused_engine.jobs.events", _reset_events_mod),
    ("fused_engine.jobs.manager", _reset_job_manager_mod),
    ("fused_engine.libraries", _reset_libraries_mod),
    ("fused_engine.storage.locking", _has_leaked_process_locks),
)


def _reset_engine_state_between_mutants(module_name: str) -> bool:
    """Reset already-loaded fused_engine caches/singletons and return True if the warm worker must recycle."""
    should_recycle = _clear_all_lru_caches(module_name)
    for mod_name, reset_fn in _ENGINE_STATE_RESETS:
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        try:
            if reset_fn(mod):
                should_recycle = True
        except Exception:
            should_recycle = True
    return should_recycle


def _set_active_mutant_id(module_name: str, mid: int) -> bool:
    mod = sys.modules.get(module_name)
    setter = getattr(mod, _SCHEMATA_SETTER, None) if mod is not None else None
    os.environ[_SCHEMATA_ENV_VAR] = "0"
    if callable(setter):
        setter(0)
    should_recycle = _reset_engine_state_between_mutants(module_name)
    if mid != 0:
        os.environ[_SCHEMATA_ENV_VAR] = str(mid)
        if callable(setter):
            setter(mid)
    return should_recycle


def _format_failed_reports(reports: Sequence[Any]) -> str:
    parts = [str(getattr(rep, "longreprtext", "") or rep.nodeid) for rep in reports if rep.failed]
    return "\n".join(parts)[-_MAX_OUTPUT_CHARS:]


def _teardown_session_cleanly(session: Any) -> bool:
    """Teardown active pytest fixtures; return True if teardown failed and worker should recycle."""
    try:
        session._setupstate.teardown_exact(None)
    except Exception:
        return True
    return False


def _run_schemata_targets(
    session: Any, target_items: Sequence[Any], alarm_sec: int
) -> tuple[str | None, str, bool, bool]:
    from _pytest.runner import runtestprotocol

    with _sigalrm_guard(alarm_sec):
        session.shouldfail = False
        session.shouldstop = False
        session.testsfailed = 0
        for idx, test_item in enumerate(target_items):
            next_it = target_items[idx + 1] if idx + 1 < len(target_items) else None
            reports = runtestprotocol(test_item, log=False, nextitem=next_it)
            if any(rep.failed for rep in reports):
                td_failed = any(getattr(rep, "when", None) == "teardown" and rep.failed for rep in reports)
                return (str(test_item.nodeid), _format_failed_reports(reports), next_it is not None, td_failed)
    return (None, "", False, False)


def _execute_schemata_mutant(
    session: Any, module_name: str, mid: int, diff: str, job_id: str, target_items: Sequence[Any], alarm_sec: int
) -> tuple[dict[str, Any], bool]:
    from cosmic_ray.work_item import TestOutcome, WorkerOutcome

    should_recycle = _set_active_mutant_id(module_name, mid)
    verdict: dict[str, Any]
    try:
        killing_test, failure_output, needs_teardown, td_failed = _run_schemata_targets(
            session, target_items, alarm_sec
        )
        should_recycle = should_recycle or td_failed
        if needs_teardown:
            teardown_err = _teardown_session_cleanly(session)
            should_recycle = should_recycle or teardown_err
        outcome = TestOutcome.KILLED if killing_test is not None else TestOutcome.SURVIVED
        verdict = {
            "job_id": job_id,
            "worker_outcome": WorkerOutcome.NORMAL.value,
            "test_outcome": outcome.value,
            "killing_test": killing_test,
            "output": failure_output,
            "diff": diff,
            "needs_fallback": False,
            "recycle": should_recycle,
        }
    except _MutantTimeoutError:
        with suppress(Exception):
            session._setupstate.teardown_exact(None)
        should_recycle = True
        verdict = {
            "job_id": job_id,
            "worker_outcome": WorkerOutcome.NORMAL.value,
            "test_outcome": TestOutcome.KILLED.value,
            "killing_test": None,
            "output": "timeout",
            "diff": diff,
            "needs_fallback": False,
            "recycle": True,
        }
    except Exception:
        with suppress(Exception):
            session._setupstate.teardown_exact(None)
        should_recycle = True
        verdict = {
            "job_id": job_id,
            "worker_outcome": WorkerOutcome.EXCEPTION.value,
            "test_outcome": TestOutcome.INCOMPETENT.value,
            "killing_test": None,
            "output": traceback.format_exc()[-_MAX_OUTPUT_CHARS:],
            "diff": diff,
            "needs_fallback": False,
            "recycle": True,
        }
    finally:
        if _set_active_mutant_id(module_name, 0):
            should_recycle = True
    verdict["recycle"] = should_recycle
    return (verdict, should_recycle)


class _SchemataPytestPlugin:
    """Lightweight pytest plugin running an assigned stream of schemata mutants inside one collected session."""

    def __init__(
        self,
        compiled: Any,
        *,
        alarm_sec: int,
        next_item_fn: Callable[[], ForkWorkItem | None],
        emit_verdict_fn: Callable[[dict[str, Any]], None],
        on_ready_fn: Callable[[bool, str], None] | None,
    ) -> None:
        self._compiled = compiled
        self._alarm_sec = alarm_sec
        self._next_item_fn = next_item_fn
        self._emit_verdict_fn = emit_verdict_fn
        self._on_ready_fn = on_ready_fn
        self.ready_reported = False

    def _report_ready(self, ok: bool, error: str = "") -> None:
        if not self.ready_reported:
            self.ready_reported = True
            if self._on_ready_fn is not None:
                self._on_ready_fn(ok, error)

    def pytest_runtestloop(self, session: Any) -> bool:
        if session.testsfailed:
            self._report_ready(False, f"{session.testsfailed} collection error(s)")
            return True
        index = _CollectedSessionIndex(session.items)
        self._report_ready(True)
        while (item := self._next_item_fn()) is not None:
            mid = self._compiled.mutant_id_by_job.get(item.job_id)
            target_items = index.resolve(item.targets)
            if mid is None or target_items is None:
                self._emit_verdict_fn({"job_id": item.job_id, "needs_fallback": True})
                continue
            diff = self._compiled.diffs_by_job.get(item.job_id, "")
            item_alarm_sec = compute_alarm_seconds(item.timeout) if item.timeout is not None else self._alarm_sec
            verdict, should_recycle = _execute_schemata_mutant(
                session, self._compiled.module_name, int(mid), diff, item.job_id, target_items, item_alarm_sec
            )
            self._emit_verdict_fn(verdict)
            if should_recycle:
                break
        return True


def run_schemata_worker_loop(
    compiled: Any,
    *,
    collect_targets: Sequence[str],
    engine_root: Path,
    timeout: float,
    next_item_fn: Callable[[], ForkWorkItem | None],
    emit_verdict_fn: Callable[[dict[str, Any]], None],
    on_ready_fn: Callable[[bool, str], None] | None = None,
    overlay_dir: Path | None = None,
    basetemp: Path | None = None,
) -> None:
    """Install one schemata overlay, collect pytest once, and execute mutants pulled from next_item_fn."""
    prev_cwd = Path.cwd()
    prev_mut_env = os.environ.get(_SCHEMATA_ENV_VAR)
    _configure_child_env(engine_root)
    os.environ[_SCHEMATA_ENV_VAR] = "0"
    overrides = {
        compiled.module_name: (compiled.abs_path, compiled.schemata_source.encode("utf-8"), bool(compiled.is_pkg))
    }
    own_overlay = overlay_dir is None
    eff_overlay = _write_subprocess_overlay_dir(overrides) if overlay_dir is None else overlay_dir
    eff_basetemp = basetemp if basetemp is not None else eff_overlay / f"pytest-tmp-{os.getpid()}"
    finder, evicted = _install_overrides(overrides)
    plugin = _SchemataPytestPlugin(
        compiled,
        alarm_sec=compute_alarm_seconds(timeout),
        next_item_fn=next_item_fn,
        emit_verdict_fn=emit_verdict_fn,
        on_ready_fn=on_ready_fn,
    )
    buf = io.StringIO()
    try:
        with _prepend_pythonpath(eff_overlay, engine_root):
            target_cwd = engine_root.resolve()
            if prev_cwd.resolve() != target_cwd:
                os.chdir(target_cwd)
            pytest_mod = importlib.import_module("pytest")
            argv = [
                "-o",
                "addopts=",
                "--import-mode=importlib",
                "-p",
                "no:cov",
                "-p",
                "no:cacheprovider",
                f"--basetemp={eff_basetemp}",
                "-q",
                "--tb=no",
                *collect_targets,
            ]
            with redirect_stdout(buf), redirect_stderr(buf), suppress(SystemExit):
                pytest_mod.main(argv, plugins=[plugin])
    finally:
        if not plugin.ready_reported and on_ready_fn is not None:
            on_ready_fn(False, buf.getvalue()[-_MAX_OUTPUT_CHARS:])
        _set_active_mutant_id(compiled.module_name, 0)
        if prev_mut_env is None:
            os.environ.pop(_SCHEMATA_ENV_VAR, None)
        else:
            os.environ[_SCHEMATA_ENV_VAR] = prev_mut_env
        if Path.cwd().resolve() != prev_cwd.resolve():
            os.chdir(prev_cwd)
        _remove_overlay(finder, evicted)
        if own_overlay:
            shutil.rmtree(eff_overlay, ignore_errors=True)
        elif basetemp is None:
            shutil.rmtree(eff_basetemp, ignore_errors=True)


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("short write on child verdict pipe")
        view = view[written:]


def _decode_verdict_dict(parsed: Mapping[str, Any]) -> tuple[WorkResult, str | None]:
    from cosmic_ray.work_item import TestOutcome, WorkerOutcome, WorkResult

    w_out = WorkerOutcome(str(parsed["worker_outcome"]))
    raw_t = parsed.get("test_outcome")
    t_out = TestOutcome(str(raw_t)) if raw_t is not None else None
    raw_killer = parsed.get("killing_test")
    killer = str(raw_killer) if isinstance(raw_killer, str) and raw_killer else None
    res = WorkResult(
        worker_outcome=w_out,
        test_outcome=t_out,
        output=str(parsed.get("output") or ""),
        diff=str(parsed.get("diff") or ""),
    )
    return (res, killer)


def _parse_verdict_and_kill(
    raw: bytes, *, wait_status: int, timed_out: bool, diff: str = ""
) -> tuple[WorkResult, str | None]:
    from cosmic_ray.work_item import TestOutcome, WorkerOutcome, WorkResult

    if timed_out:
        return (
            WorkResult(
                worker_outcome=WorkerOutcome.NORMAL, test_outcome=TestOutcome.KILLED, output="timeout", diff=diff
            ),
            None,
        )
    if not raw:
        return (
            WorkResult(
                worker_outcome=WorkerOutcome.ABNORMAL,
                output=f"forked child exited abnormally without verdict (wait_status={wait_status})",
                diff=diff,
            ),
            None,
        )
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        if not isinstance(parsed, dict):
            raise TypeError("verdict payload must be a JSON object")
        return _decode_verdict_dict(parsed)
    except (ValueError, KeyError, TypeError) as exc:
        return (
            WorkResult(
                worker_outcome=WorkerOutcome.ABNORMAL,
                output=f"malformed child verdict ({exc}; wait_status={wait_status})",
                diff=diff,
            ),
            None,
        )


def parse_child_verdict(raw: bytes, *, wait_status: int, timed_out: bool, diff: str = "") -> WorkResult:
    """Convert raw child pipe bytes and wait status into a Cosmic Ray WorkResult."""
    return _parse_verdict_and_kill(raw, wait_status=wait_status, timed_out=timed_out, diff=diff)[0]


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


def _drain_fd_into(fd: int, buf: bytearray) -> bool:
    """Read available bytes from a non-blocking pipe; return True on EOF."""
    while True:
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            return False
        except OSError:
            return True
        if not chunk:
            return True
        buf.extend(chunk)


def _reap_finished_child(child: _ActiveChild) -> tuple[WorkResult, str | None]:
    with suppress(OSError):
        os.close(child.read_fd)
    try:
        _, status = os.waitpid(child.pid, 0)
    except ChildProcessError:
        status = 0
    return _parse_verdict_and_kill(bytes(child.buf), wait_status=status, timed_out=False)


def _reap_expired_children(active: dict[int, _ActiveChild], results: dict[str, WorkResult], now: float) -> None:
    expired = [child for child in active.values() if now >= child.deadline]
    for child in expired:
        active.pop(child.read_fd, None)
        with suppress(OSError):
            os.close(child.read_fd)
        status = _terminate_child(child.pid)
        results[child.job_id] = parse_child_verdict(b"", wait_status=status, timed_out=True)


def _run_single_mutant_fork_pool(
    items: Sequence[ForkWorkItem],
    *,
    engine_root: Path,
    timeout: float,
    workers: int,
    hard_timeout: float | None,
    results: dict[str, WorkResult],
    killing_tests_out: dict[str, str] | None,
    pool_overlay_root: Path,
) -> None:
    ordered = sorted(items, key=lambda it: -_effective_item_timeout(it, timeout))
    queue: deque[ForkWorkItem] = deque(ordered)
    active: dict[int, _ActiveChild] = {}
    try:
        while queue or active:
            while queue and len(active) < workers:
                item = queue.popleft()
                item_timeout = _effective_item_timeout(item, timeout)
                child = _spawn_child(
                    item,
                    engine_root=engine_root,
                    timeout=item_timeout,
                    hard_timeout=_effective_hard_timeout(item_timeout, hard_timeout),
                    other_read_fds=tuple(active.keys()),
                    overlay_base_dir=pool_overlay_root,
                )
                active[child.read_fd] = child
            wait_s = min(0.25, max(0.0, min(c.deadline for c in active.values()) - time.monotonic()))
            for fd in _wait_readable(tuple(active.keys()), wait_s):
                ready_child = active.get(fd)
                if ready_child is not None and _drain_fd_into(ready_child.read_fd, ready_child.buf):
                    active.pop(fd, None)
                    res, killer = _reap_finished_child(ready_child)
                    results[ready_child.job_id] = res
                    if killer is not None and killing_tests_out is not None:
                        killing_tests_out[ready_child.job_id] = killer
            _reap_expired_children(active, results, time.monotonic())
    finally:
        for child in list(active.values()):
            with suppress(OSError):
                os.close(child.read_fd)
            _terminate_child(child.pid)


def _schemata_child_entry(
    compiled: Any,
    *,
    collect_targets: Sequence[str],
    engine_root: Path,
    timeout: float,
    overlay_dir: Path,
    cmd_read_fd: int,
    res_write_fd: int,
    close_fds: Sequence[int],
) -> NoReturn:
    for fd in close_fds:
        with suppress(OSError):
            os.close(fd)
    setpgrp_fn = getattr(os, "setpgrp", None)
    if setpgrp_fn is not None:
        with suppress(OSError):
            setpgrp_fn()
    exit_code = 0
    cmd_file = os.fdopen(cmd_read_fd, "r", encoding="utf-8")
    try:

        def _send_line(obj: Mapping[str, Any]) -> None:
            _write_all(res_write_fd, (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))

        def _next_item() -> ForkWorkItem | None:
            line = cmd_file.readline()
            if not line:
                return None
            raw = json.loads(line)
            raw_timeout = raw.get("timeout")
            return ForkWorkItem(
                job_id=str(raw["job_id"]),
                mutations=(),
                targets=tuple(raw["targets"]),
                timeout=float(raw_timeout) if raw_timeout is not None else None,
            )

        run_schemata_worker_loop(
            compiled,
            collect_targets=collect_targets,
            engine_root=engine_root,
            timeout=timeout,
            next_item_fn=_next_item,
            emit_verdict_fn=_send_line,
            on_ready_fn=lambda ok, err: _send_line({"ready": ok, "error": err}),
            overlay_dir=overlay_dir,
        )
    except BaseException:
        exit_code = 1
    finally:
        with suppress(OSError):
            cmd_file.close()
        with suppress(OSError):
            os.close(res_write_fd)
    os._exit(exit_code)


def _spawn_schemata_worker(
    compiled: Any,
    *,
    collect_targets: Sequence[str],
    engine_root: Path,
    timeout: float,
    startup_timeout: float,
    overlay_dir: Path,
    other_fds: Sequence[int],
) -> _ActiveSchemataWorker:
    fork_fn = getattr(os, "fork", None)
    if fork_fn is None:
        raise RuntimeError("Fork executor requires POSIX os.fork()")
    assert_fork_safe()
    sys.stdout.flush()
    sys.stderr.flush()
    cmd_read_fd, cmd_write_fd = os.pipe()
    res_read_fd, res_write_fd = os.pipe()
    try:
        pid = int(fork_fn())
    except BaseException:
        for fd in (cmd_read_fd, cmd_write_fd, res_read_fd, res_write_fd):
            with suppress(OSError):
                os.close(fd)
        raise
    if pid == 0:
        _schemata_child_entry(
            compiled,
            collect_targets=collect_targets,
            engine_root=engine_root,
            timeout=timeout,
            overlay_dir=overlay_dir,
            cmd_read_fd=cmd_read_fd,
            res_write_fd=res_write_fd,
            close_fds=(cmd_write_fd, res_read_fd, *other_fds),
        )
    with suppress(OSError):
        os.close(cmd_read_fd)
    with suppress(OSError):
        os.close(res_write_fd)
    set_blocking = getattr(os, "set_blocking", None)
    if set_blocking is not None:
        with suppress(OSError):
            set_blocking(res_read_fd, False)
    return _ActiveSchemataWorker(
        pid=pid, cmd_fd=cmd_write_fd, res_fd=res_read_fd, buf=bytearray(), deadline=time.monotonic() + startup_timeout
    )


def _close_worker_cmd(worker: _ActiveSchemataWorker) -> None:
    if worker.cmd_fd >= 0:
        with suppress(OSError):
            os.close(worker.cmd_fd)
        worker.cmd_fd = -1
        if worker.in_flight is None:
            worker.deadline = time.monotonic() + _SHUTDOWN_GRACE_SECONDS


def _close_and_reap_worker(worker: _ActiveSchemataWorker, *, force_kill: bool) -> int:
    _close_worker_cmd(worker)
    with suppress(OSError):
        os.close(worker.res_fd)
    if force_kill:
        return _terminate_child(worker.pid)
    try:
        _, status = os.waitpid(worker.pid, 0)
    except ChildProcessError:
        return 0
    return status


def _pop_complete_lines(buf: bytearray) -> list[bytes]:
    lines: list[bytes] = []
    while (nl := buf.find(b"\n")) >= 0:
        lines.append(bytes(buf[:nl]))
        del buf[: nl + 1]
    return lines


def _dispatch_to_idle_workers(
    active: Mapping[int, _ActiveSchemataWorker], default_timeout: float, hard_timeout: float | None
) -> None:
    now = time.monotonic()
    for worker in active.values():
        if not worker.ready or worker.in_flight is not None or worker.cmd_fd < 0:
            continue
        grp = worker.group
        if grp is None or grp.aborted or not grp.queue:
            worker.shutdown_requested = True
            _close_worker_cmd(worker)
            continue
        item = grp.queue.popleft()
        item_timeout = _effective_item_timeout(item, default_timeout)
        payload = (
            json.dumps({"job_id": item.job_id, "targets": list(item.targets), "timeout": item_timeout}) + "\n"
        ).encode("utf-8")
        try:
            _write_all(worker.cmd_fd, payload)
        except OSError:
            grp.queue.appendleft(item)
            _close_worker_cmd(worker)
            continue
        worker.in_flight = item
        worker.deadline = now + _effective_hard_timeout(item_timeout, hard_timeout)


def _parse_json_dict(line: bytes) -> dict[str, Any] | None:
    try:
        msg = json.loads(line.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    return msg if isinstance(msg, dict) else None


def _process_schemata_line(
    worker: _ActiveSchemataWorker,
    line: bytes,
    *,
    results: dict[str, WorkResult],
    killing_tests_out: dict[str, str] | None,
    needs_fallback: list[ForkWorkItem],
) -> tuple[bool, bool]:
    """Process one NDJSON line from a warm worker; return (abort_module, recycle_worker)."""
    from cosmic_ray.work_item import WorkerOutcome, WorkResult

    msg = _parse_json_dict(line)
    if msg is None:
        return (not worker.ready, True)
    if not worker.ready:
        worker.ready = msg.get("ready") is True
        return (not worker.ready, not worker.ready)
    cur = worker.in_flight
    worker.in_flight = None
    if cur is None:
        return (False, False)
    if msg.get("needs_fallback"):
        needs_fallback.append(cur)
        return (False, False)
    try:
        res, killer = _decode_verdict_dict(msg)
    except (ValueError, KeyError, TypeError) as exc:
        results[cur.job_id] = WorkResult(
            worker_outcome=WorkerOutcome.ABNORMAL, output=f"malformed schemata verdict ({exc})"
        )
        return (False, True)
    results[cur.job_id] = res
    if killer is not None and killing_tests_out is not None:
        killing_tests_out[cur.job_id] = killer
    return (False, bool(msg.get("recycle")))


def _drain_schemata_worker(
    worker: _ActiveSchemataWorker,
    active: dict[int, _ActiveSchemataWorker],
    *,
    results: dict[str, WorkResult],
    killing_tests_out: dict[str, str] | None,
    needs_fallback: list[ForkWorkItem],
    diffs_by_job: Mapping[str, str],
) -> bool:
    """Drain one readable warm worker; return True if module-level collection failed and must abort."""
    eof = _drain_fd_into(worker.res_fd, worker.buf)
    recycle = False
    for line in _pop_complete_lines(worker.buf):
        abort_mod, should_recycle = _process_schemata_line(
            worker, line, results=results, killing_tests_out=killing_tests_out, needs_fallback=needs_fallback
        )
        if abort_mod:
            active.pop(worker.res_fd, None)
            _close_and_reap_worker(worker, force_kill=True)
            return True
        if should_recycle:
            recycle = True
    if recycle or eof:
        unexpected_idle_eof = (
            eof and not recycle and worker.ready and worker.in_flight is None and not worker.shutdown_requested
        )
        active.pop(worker.res_fd, None)
        status = _close_and_reap_worker(worker, force_kill=recycle and not eof)
        if not worker.ready or unexpected_idle_eof:
            return True
        if worker.in_flight is not None:
            jid = worker.in_flight.job_id
            results[jid] = parse_child_verdict(b"", wait_status=status, timed_out=False, diff=diffs_by_job.get(jid, ""))
            worker.in_flight = None
    return False


def _has_active_deadline(worker: _ActiveSchemataWorker) -> bool:
    return not worker.ready or worker.in_flight is not None or worker.cmd_fd < 0


def _reap_expired_schemata_workers(
    active: dict[int, _ActiveSchemataWorker],
    results: dict[str, WorkResult],
    diffs_by_job: Mapping[str, str],
    *,
    aborted_groups_out: list[_ModuleGroupState] | None = None,
) -> bool:
    now = time.monotonic()
    expired = [w for w in active.values() if _has_active_deadline(w) and now >= w.deadline]
    aborted = False
    for worker in expired:
        active.pop(worker.res_fd, None)
        status = _close_and_reap_worker(worker, force_kill=True)
        if not worker.ready or (worker.in_flight is None and not worker.shutdown_requested):
            aborted = True
            if aborted_groups_out is not None and worker.group is not None:
                aborted_groups_out.append(worker.group)
            else:
                return True
            continue
        if worker.in_flight is not None:
            jid = worker.in_flight.job_id
            diffs = worker.group.compiled.diffs_by_job if worker.group is not None else diffs_by_job
            results[jid] = parse_child_verdict(b"", wait_status=status, timed_out=True, diff=diffs.get(jid, ""))
            worker.in_flight = None
    return aborted


def _abort_schemata_group(
    group: _ModuleGroupState | None, active: dict[int, _ActiveSchemataWorker], needs_fallback: list[ForkWorkItem]
) -> None:
    if group is None or group.aborted:
        return
    group.aborted = True
    for worker in [w for w in active.values() if w.group is group]:
        active.pop(worker.res_fd, None)
        if worker.in_flight is not None:
            needs_fallback.append(worker.in_flight)
            worker.in_flight = None
        _close_and_reap_worker(worker, force_kill=True)
    needs_fallback.extend(group.queue)
    group.queue.clear()


def _schemata_wait_timeout(active: Mapping[int, _ActiveSchemataWorker]) -> float:
    deadlines = [w.deadline for w in active.values() if _has_active_deadline(w)]
    if not deadlines:
        return 0.25
    return min(0.25, max(0.0, min(deadlines) - time.monotonic()))


def _pick_next_group_to_spawn(
    groups: Sequence[_ModuleGroupState], active: Mapping[int, _ActiveSchemataWorker]
) -> _ModuleGroupState | None:
    for grp in groups:
        if grp.aborted or not grp.queue:
            continue
        starting_or_idle = sum(1 for w in active.values() if w.group is grp and w.cmd_fd >= 0 and w.in_flight is None)
        if starting_or_idle < len(grp.queue):
            return grp
    return None


def _fill_schemata_workers(
    active: dict[int, _ActiveSchemataWorker],
    groups: Sequence[_ModuleGroupState],
    *,
    max_workers: int,
    engine_root: Path,
    timeout: float,
    startup_timeout: float,
) -> None:
    while len(active) < max_workers and (grp := _pick_next_group_to_spawn(groups, active)) is not None:
        other_fds = [fd for w in active.values() for fd in (w.cmd_fd, w.res_fd) if fd >= 0]
        worker = _spawn_schemata_worker(
            grp.compiled,
            collect_targets=grp.collect_targets,
            engine_root=engine_root,
            timeout=timeout,
            startup_timeout=startup_timeout,
            overlay_dir=grp.overlay_dir,
            other_fds=other_fds,
        )
        worker.group = grp
        active[worker.res_fd] = worker


def sort_compiled_groups(
    compiled_groups: Sequence[tuple[Any, list[ForkWorkItem]]], default_timeout: float
) -> list[tuple[Any, list[ForkWorkItem]]]:
    """Order schemata file groups largest-first and items within each group longest-timeout-first."""
    ordered: list[tuple[Any, list[ForkWorkItem]]] = [
        (compiled, sorted(mod_items, key=lambda it: -_effective_item_timeout(it, default_timeout)))
        for compiled, mod_items in compiled_groups
    ]
    ordered.sort(
        key=lambda pair: (
            -len(pair[1]),
            -sum(_effective_item_timeout(it, default_timeout) for it in pair[1]),
            str(pair[0].module_name),
        )
    )
    return ordered


def _init_module_group_states(
    compiled_groups: Sequence[tuple[Any, list[ForkWorkItem]]],
    *,
    default_timeout: float,
    pool_overlay_root: Path,
    needs_fallback: list[ForkWorkItem],
) -> list[_ModuleGroupState]:
    states: list[_ModuleGroupState] = []
    for compiled, mod_items in sort_compiled_groups(compiled_groups, default_timeout):
        collect_targets = list(dict.fromkeys(t.partition("::")[0] for item in mod_items for t in item.targets))
        if not collect_targets:
            needs_fallback.extend(mod_items)
            continue
        overrides = {
            compiled.module_name: (compiled.abs_path, compiled.schemata_source.encode("utf-8"), bool(compiled.is_pkg))
        }
        overlay_dir = _write_subprocess_overlay_dir(overrides, base_dir=pool_overlay_root)
        states.append(
            _ModuleGroupState(
                compiled=compiled, collect_targets=collect_targets, overlay_dir=overlay_dir, queue=deque(mod_items)
            )
        )
    return states


def _drain_ready_schemata_workers(
    active: dict[int, _ActiveSchemataWorker],
    *,
    results: dict[str, WorkResult],
    killing_tests_out: dict[str, str] | None,
    needs_fallback: list[ForkWorkItem],
) -> None:
    for fd in _wait_readable(tuple(active.keys()), _schemata_wait_timeout(active)):
        ready_w = active.get(fd)
        if ready_w is None:
            continue
        diffs = ready_w.group.compiled.diffs_by_job if ready_w.group is not None else {}
        if _drain_schemata_worker(
            ready_w,
            active,
            results=results,
            killing_tests_out=killing_tests_out,
            needs_fallback=needs_fallback,
            diffs_by_job=diffs,
        ):
            _abort_schemata_group(ready_w.group, active, needs_fallback)


def _run_schemata_groups_pool(
    compiled_groups: Sequence[tuple[Any, list[ForkWorkItem]]],
    *,
    engine_root: Path,
    timeout: float,
    workers: int,
    hard_timeout: float | None,
    results: dict[str, WorkResult],
    killing_tests_out: dict[str, str] | None,
    pool_overlay_root: Path,
) -> list[ForkWorkItem]:
    needs_fallback: list[ForkWorkItem] = []
    groups = _init_module_group_states(
        compiled_groups, default_timeout=timeout, pool_overlay_root=pool_overlay_root, needs_fallback=needs_fallback
    )
    if not groups:
        return needs_fallback
    startup_timeout = max(_effective_hard_timeout(timeout, hard_timeout), _STARTUP_TIMEOUT_FLOOR_SECONDS)
    active: dict[int, _ActiveSchemataWorker] = {}
    try:
        while active or any(not g.aborted and g.queue for g in groups):
            _fill_schemata_workers(
                active,
                groups,
                max_workers=workers,
                engine_root=engine_root,
                timeout=timeout,
                startup_timeout=startup_timeout,
            )
            _dispatch_to_idle_workers(active, timeout, hard_timeout)
            if not active:
                break
            _drain_ready_schemata_workers(
                active, results=results, killing_tests_out=killing_tests_out, needs_fallback=needs_fallback
            )
            aborted_groups: list[_ModuleGroupState] = []
            if active:
                _reap_expired_schemata_workers(active, results, {}, aborted_groups_out=aborted_groups)
            for grp in aborted_groups:
                _abort_schemata_group(grp, active, needs_fallback)
    finally:
        for worker in list(active.values()):
            _close_and_reap_worker(worker, force_kill=True)
        for grp in groups:
            shutil.rmtree(grp.overlay_dir, ignore_errors=True)
    return needs_fallback


def _run_schemata_module_pool(
    compiled: Any,
    items: Sequence[ForkWorkItem],
    *,
    engine_root: Path,
    timeout: float,
    workers: int,
    hard_timeout: float | None,
    results: dict[str, WorkResult],
    killing_tests_out: dict[str, str] | None,
    pool_overlay_root: Path,
) -> list[ForkWorkItem]:
    return _run_schemata_groups_pool(
        [(compiled, list(items))],
        engine_root=engine_root,
        timeout=timeout,
        workers=workers,
        hard_timeout=hard_timeout,
        results=results,
        killing_tests_out=killing_tests_out,
        pool_overlay_root=pool_overlay_root,
    )


def _group_single_module_items(
    items: Sequence[ForkWorkItem], engine_root: Path
) -> tuple[dict[Path, list[ForkWorkItem]], list[ForkWorkItem]]:
    by_path: dict[Path, list[ForkWorkItem]] = {}
    fallback: list[ForkWorkItem] = []
    for item in items:
        if len(item.mutations) != 1:
            fallback.append(item)
            continue
        abs_path = _resolve_abs_module_path(item.mutations[0].module_path, engine_root)
        if not abs_path.is_file():
            fallback.append(item)
            continue
        by_path.setdefault(abs_path, []).append(item)
    return (by_path, fallback)


def _partition_schemata_items(
    items: Sequence[ForkWorkItem], engine_root: Path
) -> tuple[list[tuple[Any, list[ForkWorkItem]]], list[ForkWorkItem]]:
    by_path, fallback = _group_single_module_items(items, engine_root)
    if not by_path:
        return ([], fallback)

    schemata_mod = _load_sibling_tool("fuse_cr_schemata", "cr_schemata.py")
    cov_mod = _load_sibling_tool("fuse_cr_cov_select", "cr_cov_select.py")
    compiled_groups: list[tuple[Any, list[ForkWorkItem]]] = []
    for abs_path, mod_items in by_path.items():
        imp_lines = cov_mod.build_import_time_lines(abs_path)
        compiled = schemata_mod.compile_module_schemata(
            abs_path, mod_items, engine_root=engine_root, import_time_lines=imp_lines
        )
        by_id = {it.job_id: it for it in mod_items}
        inlined = [by_id[jid] for jid in compiled.mutant_id_by_job if jid in by_id]
        fallback.extend(by_id[jid] for jid in compiled.fallback_job_ids if jid in by_id)
        if inlined:
            compiled_groups.append((compiled, inlined))
    return (compiled_groups, fallback)


def run_fork_pool(
    items: Sequence[ForkWorkItem],
    *,
    engine_root: Path,
    timeout: float,
    workers: int,
    hard_timeout: float | None = None,
    use_schemata: bool = True,
    killing_tests_out: dict[str, str] | None = None,
) -> dict[str, WorkResult]:
    """Execute ForkWorkItems via persistent schemata workers and single-mutant os.fork() fallback."""
    if getattr(os, "fork", None) is None:
        raise RuntimeError("Fork executor requires POSIX os.fork()")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    results: dict[str, WorkResult] = {}
    pool_overlay_root = Path(tempfile.mkdtemp(prefix="fuse-fork-pool-"))
    try:
        if use_schemata:
            compiled_groups, fallback_items = _partition_schemata_items(items, engine_root)
            if compiled_groups:
                runtime_fb = _run_schemata_groups_pool(
                    compiled_groups,
                    engine_root=engine_root,
                    timeout=timeout,
                    workers=workers,
                    hard_timeout=hard_timeout,
                    results=results,
                    killing_tests_out=killing_tests_out,
                    pool_overlay_root=pool_overlay_root,
                )
                fallback_items.extend(runtime_fb)
        else:
            fallback_items = list(items)
        if fallback_items:
            _run_single_mutant_fork_pool(
                fallback_items,
                engine_root=engine_root,
                timeout=timeout,
                workers=workers,
                hard_timeout=hard_timeout,
                results=results,
                killing_tests_out=killing_tests_out,
                pool_overlay_root=pool_overlay_root,
            )
    finally:
        shutil.rmtree(pool_overlay_root, ignore_errors=True)
    return results


def load_pending_fork_items(
    db_path: Path,
    plan: Mapping[str, list[str] | None],
    *,
    fallback_tests: Sequence[str],
    engine_root: Path,
    resolve_targets_fn: Callable[[list[str] | None, Sequence[str], Path], tuple[list[str], bool]],
    fallback_killers: Mapping[str, str] | None = None,
    item_timeouts: Mapping[str, float] | None = None,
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
                if fallback_killers and (killer := fallback_killers.get(str(item.job_id))):
                    targets = list(dict.fromkeys([killer, *targets]))
            specs = tuple(
                ForkMutationSpec(
                    module_path=Path(spec.module_path),
                    operator_name=str(spec.operator_name),
                    occurrence=int(spec.occurrence),
                    operator_args=dict(getattr(spec, "operator_args", None) or {}),
                )
                for spec in item.mutations
            )
            jid = str(item.job_id)
            item_to = item_timeouts.get(jid) if item_timeouts else None
            fork_items.append(ForkWorkItem(job_id=jid, mutations=specs, targets=tuple(targets), timeout=item_to))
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
    killing_tests_out: dict[str, str] | None = None,
    fallback_killers: Mapping[str, str] | None = None,
    item_timeouts: Mapping[str, float] | None = None,
) -> tuple[int, int]:
    """Snapshot pending items, close SQLite, pre-import, run fork pool, and persist WorkResults."""
    from cosmic_ray.work_db import WorkDB, use_db

    items, targeted_cnt, fallback_cnt = load_pending_fork_items(
        db_path,
        plan,
        fallback_tests=fallback_tests,
        engine_root=engine_root,
        resolve_targets_fn=resolve_targets_fn,
        fallback_killers=fallback_killers,
        item_timeouts=item_timeouts,
    )
    if not items:
        return (0, 0)
    preimport_fork_safe_modules()
    pool_kwargs: dict[str, Any] = {"engine_root": engine_root, "timeout": timeout, "workers": workers}
    if killing_tests_out is not None:
        pool_kwargs["killing_tests_out"] = killing_tests_out
    results = run_fork_pool(items, **pool_kwargs)
    with use_db(db_path, WorkDB.Mode.open) as work_db:
        for item in items:
            if (res := results.get(item.job_id)) is not None:
                work_db.set_result(item.job_id, res)
    return (targeted_cnt, fallback_cnt)
