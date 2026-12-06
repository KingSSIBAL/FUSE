"""Cross-process and in-process project directory lockfile management (F-01)."""

from __future__ import annotations

import os
import threading
from contextlib import suppress
from pathlib import Path
from typing import Any

import portalocker

_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[Path, portalocker.Lock] = {}


class ProjectLockError(RuntimeError):
    """Raised when <project>/.fuse.lock is already held by another process or handle (F-01)."""


class ProjectStoreClosedError(RuntimeError):
    """Raised when an operation is attempted on a closed ProjectStore."""


def acquire_project_lock(store: Any, *, allow_reentrant: bool = True) -> None:
    if store.in_memory:
        return
    store.project_dir.mkdir(parents=True, exist_ok=True)
    resolved = store.lock_path.resolve()
    with _PROCESS_LOCKS_GUARD:
        if store._holds_lock:
            if not allow_reentrant:
                raise ProjectLockError(f"Project folder is already locked: {store.project_dir}")
            return
        if resolved in _PROCESS_LOCKS:
            raise ProjectLockError(f"Project folder is already locked: {store.project_dir}")
        lk = portalocker.Lock(str(resolved), mode="a+", flags=portalocker.LOCK_EX | portalocker.LOCK_NB)
        try:
            fh = lk.acquire(timeout=0, check_interval=0.01, fail_when_locked=True)
            with suppress(OSError):
                fh.seek(0)
                fh.truncate()
                fh.write(f"{os.getpid()}\n")
                fh.flush()
        except (portalocker.exceptions.BaseLockException, OSError) as exc:
            with suppress(portalocker.exceptions.BaseLockException, OSError):
                lk.release()
            raise ProjectLockError(f"Project folder is locked by another FUSE instance: {store.project_dir}") from exc
        _PROCESS_LOCKS[resolved] = lk
        store._holds_lock = True


def release_project_lock(store: Any) -> None:
    if not store.in_memory and store._holds_lock:
        with _PROCESS_LOCKS_GUARD:
            store._holds_lock = False
            if (lk := _PROCESS_LOCKS.pop(store.lock_path.resolve(), None)) is not None:
                with suppress(portalocker.exceptions.BaseLockException, OSError):
                    lk.release()


def is_path_locked_in_process(lock_path: Path | str) -> bool:
    with _PROCESS_LOCKS_GUARD:
        return Path(lock_path).resolve() in _PROCESS_LOCKS
