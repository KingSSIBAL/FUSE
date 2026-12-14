"""Local path validation, root confinement, resource discovery, and atomic Parquet I/O."""

from __future__ import annotations

import os
import re
import sys
import uuid
from contextlib import suppress
from pathlib import Path, PureWindowsPath
from typing import Any

import tenacity

from fused_engine.sqlutil.identifiers import sql_str

_PQ_OPTS = "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880)"
_WIN_DRIVE_PREFIXES: tuple[str, ...] = tuple(f"{c}:\\" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
WIN_RESERVED_DEVICE_RE = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?$", re.IGNORECASE)


def is_unc_or_device_path(raw: Path | str) -> bool:
    s = str(raw).strip()
    if len(s) >= 2 and s[0] in ("\\", "/") and s[1] in ("\\", "/"):
        return True
    return len(s) >= 4 and s[0] in ("\\", "/") and s[1:3] == "??" and s[3] in ("\\", "/")


def is_reserved_windows_device_name(name: str) -> bool:
    return bool(WIN_RESERVED_DEVICE_RE.match(name))


def has_relative_drive(raw: Path | str) -> bool:
    p = Path(raw)
    win_p = PureWindowsPath(str(raw))
    return bool((p.drive and not p.is_absolute()) or (win_p.drive and not win_p.is_absolute()))


def is_within_dir(target_real: str | Path, root_real: str | Path, *, strict_inside: bool = False) -> bool:
    t_norm = os.path.normcase(str(target_real))
    r_norm = os.path.normcase(str(root_real))
    if not strict_inside and t_norm == r_norm:
        return True
    prefix = r_norm if r_norm.endswith(os.sep) else r_norm + os.sep
    return t_norm.startswith(prefix)


def _fold_case_prefix(resolved: str, root_real: str, prefix: str) -> str:
    if not resolved.startswith(prefix) and os.path.normcase(resolved).startswith(os.path.normcase(prefix)):
        return root_real + resolved[len(root_real) :]
    return resolved


def confine_path_to_root(
    raw_target: Path | str,
    allowed_root: Path | str,
    *,
    subject: str = "Path",
    root_label: str = "allowed directory",
    strict_inside: bool = True,
) -> Path:
    if has_relative_drive(raw_target):
        raise ValueError(f"{subject} must not use a drive-relative path.")
    root_real = os.path.normpath(os.path.realpath(allowed_root))
    target_p = Path(raw_target)
    candidate = target_p if target_p.is_absolute() else Path(root_real) / target_p
    resolved = os.path.normpath(os.path.realpath(candidate))
    if not is_within_dir(resolved, root_real, strict_inside=strict_inside):
        raise ValueError(f"{subject} must remain inside the {root_label}.")
    if not strict_inside and os.path.normcase(resolved) == os.path.normcase(root_real):
        return Path(root_real)
    prefix = f"{root_real.rstrip(os.sep)}{os.sep}"
    resolved = os.path.normpath(_fold_case_prefix(resolved, root_real, prefix))
    if not resolved.startswith(prefix):
        raise ValueError(f"{subject} must remain inside the {root_label}.")
    return Path(resolved)


def _assert_not_unc(val: Path | str, subject: str) -> None:
    if is_unc_or_device_path(val):
        raise ValueError(f"{subject} must reside on a local drive root.")


def resolve_local_abs_path(raw: Path | str, *, subject: str = "Path", expand_user: bool = False) -> Path:
    _assert_not_unc(raw, subject)
    expanded: Path | str = os.path.expanduser(str(raw)) if expand_user else raw  # noqa: PTH111
    if expand_user:
        _assert_not_unc(expanded, subject)
    resolved_abs = os.path.normpath(os.path.realpath(expanded))
    _assert_not_unc(resolved_abs, subject)
    allowed_prefix: str | tuple[str, ...] = _WIN_DRIVE_PREFIXES if os.name == "nt" else os.sep
    if not resolved_abs.startswith(allowed_prefix):
        msg = (
            f"{subject} must reside on a local drive root."
            if os.name == "nt"
            else f"{subject} must reside under the local filesystem root."
        )
        raise ValueError(msg)
    return Path(resolved_abs)


def resolve_resources_dir() -> Path:
    if env_dir := os.environ.get("FUSE_RESOURCES_DIR"):
        return Path(env_dir)
    pkg_file = getattr(sys.modules.get("fused_engine.sqlutil"), "__file__", None) or __file__
    here = Path(pkg_file).resolve()
    for p in here.parents:
        if (cand := p / "resources").is_dir():
            return cand
    if sys.executable and (ec := Path(sys.executable).resolve().parent / "resources").is_dir():
        return ec
    base = here.parents[min(3, len(here.parents) - 1)] if here.parents else here.parent
    return base / "resources"


def _fsync_file(path: Path) -> None:
    if not path.is_file():
        return
    try:
        with path.open("r+b") as fh:
            os.fsync(fh.fileno())
    except PermissionError:
        if sys.platform == "win32":
            raise
        with path.open("rb") as fh:
            os.fsync(fh.fileno())


def _fsync_dir(directory: Path) -> None:
    if sys.platform == "win32":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(directory, flags)
    except OSError:
        return
    try:
        with suppress(OSError):
            os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


@tenacity.retry(
    retry=tenacity.retry_if_exception_type((PermissionError, OSError)),
    stop=tenacity.stop_after_attempt(5),
    wait=tenacity.wait_exponential(multiplier=0.05, min=0.05, max=0.5),
    reraise=True,
)
def replace_atomic(src: Path | str, dst: Path | str) -> None:
    src_p, dst_p = Path(src), Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    _fsync_file(src_p)
    src_p.replace(dst_p)
    _fsync_dir(dst_p.parent)


def copy_parquet_atomic(con: Any, select_sql: str, dest: Path | str) -> int:
    dst = Path(dest).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f"{dst.stem}.tmp_{uuid.uuid4().hex[:8]}.parquet"
    swap = getattr(sys.modules.get("fused_engine.sqlutil"), "replace_atomic", replace_atomic)
    try:
        con.execute(f"COPY ({select_sql}) TO {sql_str(tmp)} {_PQ_OPTS}")
        swap(tmp, dst)
        try:
            pq = __import__("pyarrow.parquet", fromlist=["read_metadata"])
            return int(pq.read_metadata(dst).num_rows)
        except Exception:
            row = con.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(dst)})").fetchone()  # noqa: S608
            return int(row[0]) if row and row[0] is not None else 0
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


def is_valid_parquet(f: Path | str) -> bool:
    n, bad = Path(f).name, (".tmp.parquet", ".part.parquet")
    return n.endswith(".parquet") and ".tmp_" not in n and not n.endswith(bad)


_PROJECT_SUBDIRS = ("sources", "cache", "pairs", "models", "review", "exports", "libraries")
_WIN_ABS_RE = re.compile(r"^[A-Za-z]:/")


def _extract_rel_from_moved_abs(raw_posix: str, project_dir: Path) -> str | None:
    for sub in _PROJECT_SUBDIRS:
        marker = f"/{sub}/"
        if marker in raw_posix:
            rel = f"{sub}/{raw_posix.rsplit(marker, 1)[1]}".strip("/")
            if (project_dir / rel).exists():
                return rel
    return None


def normalize_project_rel_posix(raw: str, project_dir: Path | None) -> str:
    """Normalize project-internal paths to portable relative POSIX strings while preserving external/virtual paths."""
    cleaned = raw.strip()
    if not cleaned or cleaned == ":memory:":
        return raw
    if "/" not in cleaned and "\\" not in cleaned and not Path(cleaned).suffix:
        return raw
    posix = cleaned.replace("\\", "/")
    cand = Path(cleaned)
    if not cand.is_absolute() and not _WIN_ABS_RE.match(posix):
        return posix[2:] if posix.startswith("./") else posix
    if project_dir is not None:
        if cand.is_absolute():
            with suppress(ValueError, OSError):
                return cand.resolve().relative_to(project_dir.resolve()).as_posix()
        if rel := _extract_rel_from_moved_abs(posix, project_dir):
            return rel
    return cleaned
