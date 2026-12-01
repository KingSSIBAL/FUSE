"""ProjectStore: SQLite state, lockfile (F-01), staleness (G-05), and governed :memory: DuckDB (P-01, A-08)."""

from __future__ import annotations

import copy
import hashlib
import logging
import os
import shutil
import tempfile
import threading
import unicodedata
import uuid
from contextlib import closing, contextmanager, nullcontext, suppress
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import duckdb
import phonenumbers
import portalocker
import yaml
from doublemetaphone import doublemetaphone as _dm
from sqlalchemy import select, text

from fused_engine.errors import FuseProblemError
from fused_engine.governor import MIN_DUCKDB_MEMORY_BYTES, MemoryGovernor
from fused_engine.logging import _format_utc_z
from fused_engine.sqlutil import (
    copy_parquet_atomic,
    drop_rel,
    escape_identifier,
    format_mapped_select_cols,
    invalidate_tf_cache,
    is_valid_parquet,
    project_select_sql,
    register_sql_macros,
    resolve_resources_dir,
    resolve_source_column_mapping,
    sql_str,
)
from fused_engine.sqlutil import replace_atomic as replace_atomic
from fused_engine.storage.database import CURRENT_SCHEMA_VERSION, backup_sqlite, create_session_factory, create_sqlite_engine, run_migrations, with_db_retry
from fused_engine.storage.models import AuditLog, Meta, ModelVersion, _utc_now, canonical_model_version_id

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from sqlalchemy import Engine
    from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)
StageName = Literal["ingest", "normalize", "blocking", "comparisons", "training", "predict", "review", "dashboard", "outputs", "export"]
DOWNSTREAM_DEPENDENTS: dict[StageName, tuple[StageName, ...]] = {
    "ingest": ("normalize", "blocking", "comparisons", "training", "predict", "review", "dashboard", "outputs", "export"),
    "normalize": ("blocking", "comparisons", "training", "predict", "review", "dashboard", "outputs", "export"),
    "blocking": ("predict", "review", "dashboard", "outputs", "export"),
    "comparisons": ("training", "predict", "review", "dashboard", "outputs", "export"),
    "training": ("predict", "review", "dashboard", "outputs", "export"),
    "predict": ("review", "dashboard", "outputs", "export"),
    "review": ("dashboard", "outputs", "export"),
    "dashboard": (),
    "outputs": ("export",),
    "export": (),
}
DEFAULT_STALE_REASONS: dict[StageName, str] = {
    "ingest": "Source dataset modified",
    "normalize": "Normalization macros or libraries modified",
    "blocking": "Blocking rules modified",
    "comparisons": "Comparison levels modified",
    "training": "Active model or review round modified",
    "predict": "Predictions or clustering modified",
    "review": "Clerical review labels modified",
    "dashboard": "Evaluation metrics modified",
    "outputs": "Cluster outputs modified",
    "export": "Export configuration modified",
}
_STAGE_INIT = (
    ("ingest", "ready"),
    ("normalize", "not_started"),
    ("blocking", "not_started"),
    ("comparisons", "not_started"),
    ("training", "locked"),
    ("predict", "locked"),
    ("review", "locked"),
    ("dashboard", "locked"),
    ("outputs", "locked"),
    ("export", "locked"),
)
_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[Path, portalocker.Lock] = {}
_SX = str.maketrans("AEIOUYHWBFPVCSKGJQXZDTLMNR", "000000**111122222222334556")


class ProjectLockError(RuntimeError):
    """Raised when <project>/.fuse.lock is already held by another process or handle (F-01)."""


def hash16(payload: str | bytes) -> str:
    return hashlib.sha256(payload.encode("utf-8") if isinstance(payload, str) else payload).hexdigest()[:16]


def _fused_appdir() -> Path | None:
    return Path(v) if (v := os.environ.get("FUSED_APPDIR", "").strip()) else None


def default_stage_state() -> dict[str, dict[str, Any]]:
    return {k: {"status": st, "stale_reason": None, "stale_since": None} for k, st in _STAGE_INIT}


_UNLOCK_ON_DONE: dict[StageName, tuple[StageName, ...]] = {"ingest": ("normalize", "blocking", "comparisons"), "training": ("predict", "outputs", "export"), "predict": ("review", "dashboard", "outputs", "export")}


def _unlock_ready_stages(norm: dict[str, dict[str, Any]], stage: StageName) -> None:
    targets: tuple[StageName, ...] = _UNLOCK_ON_DONE.get(stage, ())
    if not targets and stage in ("normalize", "blocking", "comparisons") and norm["blocking"]["status"] == "done" and norm["comparisons"]["status"] == "done":
        targets = ("training",)
    for nxt in targets:
        if norm[nxt]["status"] in ("not_started", "locked"):
            norm[nxt]["status"] = "ready"


class StalenessGraph:
    @staticmethod
    def ensure_initialized(state: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
        base = default_stage_state()
        for k, v in (state or {}).items():
            if isinstance(v, dict):
                st = str(v.get("status", base[k]["status"] if k in base else "stale"))
                base[k] = {"status": st, "stale_reason": v.get("stale_reason"), "stale_since": v.get("stale_since")}
        return base

    @classmethod
    def mark_stage_done(cls, state: dict[str, Any] | None, stage: StageName, *, invalidate_downstream: bool = False, reason: str | None = None) -> dict[str, dict[str, Any]]:
        norm = cls.ensure_initialized(state)
        norm[stage] = {"status": "done", "stale_reason": None, "stale_since": None}
        if invalidate_downstream:
            norm = cls.invalidate_downstream(norm, stage, reason=reason)
        _unlock_ready_stages(norm, stage)
        return norm

    @classmethod
    def invalidate_downstream(cls, state: dict[str, Any] | None, edited_stage: StageName, *, reason: str | None = None) -> dict[str, dict[str, Any]]:
        norm, now_iso = cls.ensure_initialized(state), _format_utc_z()
        msg = reason or DEFAULT_STALE_REASONS.get(edited_stage, "Upstream stage modified")
        for dep in DOWNSTREAM_DEPENDENTS.get(edited_stage, ()):
            if norm[dep]["status"] == "done":
                norm[dep] = {"status": "stale", "stale_reason": msg, "stale_since": now_iso}
        return norm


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
        _PROCESS_LOCKS[resolved], store._holds_lock = lk, True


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


def _sweep_spill_dir(directory: Path) -> bool:
    if not directory.exists():
        return True
    try:
        items = list(directory.iterdir())
    except OSError as exc:
        logger.warning("Failed to list %s for orphan spills: %s", directory, exc)
        return False
    for it in items:
        with suppress(OSError):
            shutil.rmtree(it, ignore_errors=True) if it.is_dir() and not it.is_symlink() else it.unlink(missing_ok=True)
    return True


def _unlink_invalid_parquets(paths: Any) -> None:
    with suppress(OSError):
        for p in paths:
            if not is_valid_parquet(p):
                with suppress(OSError):
                    p.unlink(missing_ok=True)


def clean_orphan_spills(store: Any) -> None:
    if store.in_memory:
        store._spills_cleaned = True
    elif store._duckdb_con is None:
        cleaned = _sweep_spill_dir(store.temp_dir)
        fb = Path(tempfile.gettempdir()) / "fused_temp" / hash16(str(store.project_dir.resolve()))
        if fb.resolve() != store.temp_dir.resolve():
            _sweep_spill_dir(fb)
        _unlink_invalid_parquets(store.project_dir.glob("*.parquet"))
        for d in (store.sources_dir, store.cache_dir, store.pairs_dir, store.exports_dir, store.project_dir / "review"):
            if d.is_dir():
                _unlink_invalid_parquets(d.rglob("*.parquet"))
        store._spills_cleaned = store._spills_cleaned or cleaned


def _find_bundled_extension_dir() -> Path | None:
    ver_dir, app_dir = f"v{duckdb.__version__}", _fused_appdir()
    if app_dir is not None:
        p = app_dir / "resources" / "duckdb_extensions" / ver_dir / "windows_amd64"
        return p if p.is_dir() and any(p.glob("*.duckdb_extension")) else None
    cands: list[Path] = []
    with suppress(Exception):
        r = resolve_resources_dir()
        cands.extend((r / "duckdb_extensions" / ver_dir / "windows_amd64", r / "duckdb_extensions", r / "extensions"))
    h4 = Path(__file__).resolve().parents[4] / "resources"
    cands.extend((h4 / "duckdb_extensions" / ver_dir / "windows_amd64", h4 / "duckdb_extensions", h4 / "extensions"))
    cands.append(Path(__file__).resolve().parent.parent / "resources" / "extensions")
    return next((c for c in cands if c.is_dir() and any(c.glob("*.duckdb_extension"))), None)


def _ext_err(code: str, detail: str, rem: str) -> FuseProblemError:
    return FuseProblemError(status_code=500, detail=detail, code=code, remediation=rem)


def load_bundled_extensions(con: duckdb.DuckDBPyConnection) -> None:
    app_dir, ext_dir, ver = _fused_appdir(), _find_bundled_extension_dir(), duckdb.__version__
    reinstall = f"Reinstall FUSE with DuckDB v{ver} offline extensions intact."
    if ext_dir is None:
        if app_dir is not None:
            msg = f"Bundled DuckDB extension 'resources/duckdb_extensions/v{ver}/windows_amd64' is missing under '{app_dir}' for DuckDB v{ver}."
            raise _ext_err("DUCKDB_EXTENSION_MISSING", msg, reinstall)
        return
    for name in ("splink_udfs", "excel"):
        if (ef := ext_dir / f"{name}.duckdb_extension").is_file():
            try:
                con.execute(f"LOAD {sql_str(ef)};")
            except Exception as exc:
                msg = f"Failed to load bundled DuckDB extension '{name}' from '{ef}' for DuckDB v{ver}: {exc}"
                raise _ext_err("DUCKDB_EXTENSION_ABI_MISMATCH", msg, f"Bundle '{name}.duckdb_extension' compiled for DuckDB v{ver}.") from exc
        elif app_dir is not None:
            msg = f"Bundled DuckDB extension '{name}.duckdb_extension' is missing under '{app_dir}' for DuckDB v{ver}."
            raise _ext_err("DUCKDB_EXTENSION_MISSING", msg, reinstall)


def apply_governor_limits(store: Any, con: duckdb.DuckDBPyConnection | None = None, estimated_spill_bytes: int = 0) -> None:
    if con is None and store._duckdb_con is None:
        return
    with nullcontext(con) if con is not None else closing(store.get_duckdb_cursor()) as tc:
        mem_s = store.governor.format_bytes_for_duckdb(store.governor.calculate_duckdb_memory_limit())
        stmts = (f"SET memory_limit = {sql_str(mem_s)}", f"SET threads = {store.governor.calculate_threads()}", "SET preserve_insertion_order = false", "PRAGMA autoinstall_known_extensions=false", "PRAGMA autoload_known_extensions=false")
        for stmt in stmts:
            tc.execute(f"{stmt};")
        if store.in_memory:
            return
        tdir, max_s = store.governor.resolve_temp_directory(store.temp_dir, estimated_spill_bytes)
        tdir = tdir / hash16(str(store.project_dir.resolve())) if tdir != store.temp_dir else tdir
        try:
            tdir.mkdir(parents=True, exist_ok=True)
        except OSError:
            tdir = store.temp_dir
            tdir.mkdir(parents=True, exist_ok=True)
            max_s = max(MIN_DUCKDB_MEMORY_BYTES, store.governor.get_disk_free_bytes(str(tdir)) - 2 * 1024**3)
        tc.execute(f"SET temp_directory = {sql_str(tdir)};")
        tc.execute(f"SET max_temp_directory_size = {sql_str(store.governor.format_bytes_for_duckdb(max_s))};")


def _format_phone_e164(raw: str | None, region: str | None = None) -> str | None:
    if raw is None or not (txt := str(raw).strip()):
        return None
    reg = "GB" if (r := (region or "").strip().upper()) == "UK" else r
    with suppress(phonenumbers.NumberParseException):
        if phonenumbers.is_possible_number(parsed := phonenumbers.parse(txt, reg or None)):
            return str(phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164))
    return None


def _ensure_udf(con: Any, name: str, fn: Any, arg_types: list[str], null_handling: str) -> None:
    with suppress(Exception):
        if con.execute("SELECT 1 FROM duckdb_functions() WHERE function_name = ? LIMIT 1;", [name]).fetchone() is None:
            con.create_function(name, fn, arg_types, "VARCHAR", null_handling=null_handling)


def register_phone_udf(con: Any) -> None:
    _ensure_udf(con, "fuse_phone_e164", _format_phone_e164, ["VARCHAR", "VARCHAR"], "special")


def register_nfkc_udf(con: Any) -> None:
    _ensure_udf(con, "fuse_nfkc", lambda s: None if s is None else unicodedata.normalize("NFKC", str(s)), ["VARCHAR"], "default")
    register_phone_udf(con)


def double_metaphone(val: Any) -> list[str] | None:
    s = "" if val is None else (val if isinstance(val, str) else str(val)).strip()
    p, a = _dm(s) if s else ("", "")
    return None if val is None else ([] if not p else ([p] if a in ("", p) else [p, a]))


def soundex(val: str | None) -> str | None:
    if val is None or not (ls := [c for c in str(val).upper() if "A" <= c <= "Z"]):
        return None if val is None else ""
    out, p = [ls[0]], chr(_SX[ord(ls[0])])
    for c in (chr(_SX[ord(x)]) for x in ls[1:] if chr(_SX[ord(x)]) != "*"):
        out += [c] if c not in ("0", p) else []
        p = c
    return "".join(out)[:4].ljust(4, "0")


def _ok(con: duckdb.DuckDBPyConnection, q: str) -> bool:
    with suppress(Exception):
        return con.execute(q) is not None
    return False


def register_phonetic_udfs(con: duckdb.DuckDBPyConnection) -> None:
    with suppress(Exception):
        con.execute("PRAGMA autoinstall_known_extensions=false; PRAGMA autoload_known_extensions=false;")
    q = "SELECT double_metaphone('Smith');"
    if not _ok(con, q):
        d = _find_bundled_extension_dir()
        f = d / "splink_udfs.duckdb_extension" if d else None
        if not (f and f.is_file() and _ok(con, f"LOAD {sql_str(f.as_posix())};") and _ok(con, q)):
            with suppress(Exception):
                vt = duckdb.sqltypes.VARCHAR
                con.create_function("double_metaphone", double_metaphone, [vt], duckdb.list_type(vt))
    if not _ok(con, "SELECT soundex('Smith');"):
        with suppress(Exception):
            con.create_function("soundex", soundex, ["VARCHAR"], "VARCHAR")
    register_nfkc_udf(con)


def _ver_key(path: Path) -> tuple[int, int, str]:
    s = path.stem if path.suffix == ".parquet" else path.name
    v = s[1:] if s.startswith("v") and s[1:].isdigit() else (s.rsplit("_v", 1)[1] if "_v" in s and s.rsplit("_v", 1)[1].isdigit() else "")
    return (1, int(v), s) if v else (0, 0, s)


def _valid_pqs(d: Path) -> list[Path]:
    return [p for p in d.glob("*.parquet") if is_valid_parquet(p)]


def _mount_view(con: duckdb.DuckDBPyConnection, name: str, select_sql: str, mounted: list[str] | None = None) -> None:
    with suppress(Exception):
        con.execute(f"DROP TABLE IF EXISTS {escape_identifier(name)}")
    con.execute(f"CREATE OR REPLACE VIEW {escape_identifier(name)} AS {select_sql}")
    if mounted is not None and name not in mounted:
        mounted.append(name)


def _hydrate_sources(tc: duckdb.DuckDBPyConnection, sdir: Path, cfg: dict[str, Any], mounted: list[str]) -> None:
    cfg_srcs = [s for s in (cfg.get("sources") or []) if isinstance(s, dict)]
    for pq_f in sorted(_valid_pqs(sdir)):
        vn, rpq = pq_f.stem if pq_f.stem.startswith("src_") else f"src_{pq_f.stem}", pq_f.resolve()
        with suppress(Exception):
            cols = [r[0] for r in tc.execute(f"DESCRIBE SELECT * FROM read_parquet({sql_str(rpq)})").fetchall()]
            cmap = resolve_source_column_mapping(cfg_srcs, pq_f.stem, cols)
            sel = ", ".join(format_mapped_select_cols(cols, cmap)) if cmap else "*"
            row_expr = "" if "__row" in cols else "row_number() OVER () AS __row, "
            _mount_view(tc, vn, f"SELECT {row_expr}{sel} FROM read_parquet({sql_str(rpq)})", mounted)


def _active_ver(cfg: dict[str, Any]) -> str:
    raw_av = str(cfg.get("active_model_version") or "").strip()
    return canonical_model_version_id(raw_av) if raw_av else ""


def _bind_ver(by_ver: dict[str, str], prefix: str, d: str, sql: str) -> None:
    if d.isdigit():
        by_ver.setdefault(f"{prefix}v{int(d)}", sql)
        by_ver.setdefault(f"{prefix}v{int(d):04d}", sql)


def _hydrate_cache(tc: duckdb.DuckDBPyConnection, cdir: Path, cfg: dict[str, Any], mounted: list[str], store: Any) -> None:
    by_ver, last_cs, av = dict[str, str](), "", _active_ver(cfg)
    for pq_f in sorted(_valid_pqs(cdir), key=_ver_key):
        sql = f"SELECT * FROM read_parquet({sql_str(pq_f.resolve())})"
        if pq_f.stem == "clusters":
            by_ver["clusters"] = sql
            continue
        with suppress(Exception):
            _mount_view(tc, pq_f.stem, sql, mounted)
            by_ver[pq_f.stem] = sql
            if pq_f.stem.startswith("clusters_v"):
                last_cs = sql
                _bind_ver(by_ver, "clusters_", pq_f.stem[10:], sql)
    has_v = any(k.startswith("clusters_v") for k in by_ver)
    chosen = by_ver.get(f"clusters_{av}") if av else None
    if not chosen and (not av or not has_v):
        chosen = by_ver.get("clusters") or last_cs
    store.clear_table_counts("clusters")
    with suppress(Exception):
        if chosen:
            _mount_view(tc, "clusters", chosen, mounted)
        else:
            drop_rel(tc, "clusters")


def _scored_bases(pdir: Path, ah: Any) -> list[Path]:
    if isinstance(ah, str) and ah and (asc := pdir / ah / "scored").is_dir():
        return [asc]
    return [b for b in (pdir / "scored", *(s / "scored" for s in pdir.iterdir() if s.is_dir() and s.name != "scored")) if b.is_dir()]


def _hydrate_pairs(tc: duckdb.DuckDBPyConnection, pdir: Path, cfg: dict[str, Any], mounted: list[str], store: Any) -> None:
    sdirs = [p for b in _scored_bases(pdir, cfg.get("active_blocking_hash")) for p in b.iterdir() if p.is_dir()]
    by_ver, last_ss, has_v, av = dict[str, str](), "", False, _active_ver(cfg)
    for vd in sorted(sdirs, key=_ver_key):
        if vf := sorted(_valid_pqs(vd)):
            sql = f"SELECT * FROM read_parquet([{', '.join(sql_str(p.resolve()) for p in vf)}], union_by_name=true)"
            with suppress(Exception):
                _mount_view(tc, f"scored_{vd.name}", sql, mounted)
                by_ver[vd.name] = by_ver[canonical_model_version_id(vd.name)] = last_ss = sql
                if (d := vd.name.removeprefix("v")).isdigit():
                    has_v = True
                    _bind_ver(by_ver, "", d, sql)
    chosen = by_ver.get(av) if av else None
    if not chosen and (not av or not has_v):
        chosen = last_ss
    store.clear_table_counts("scored_pairs")
    with suppress(Exception):
        if chosen:
            _mount_view(tc, "scored_pairs", chosen, mounted)
        else:
            drop_rel(tc, "scored_pairs")


def hydrate_views(store: Any, con: duckdb.DuckDBPyConnection | None = None) -> list[str]:
    if store.in_memory:
        return []
    if con is None and store._duckdb_con is None:
        store.get_duckdb_connection()
        return list(getattr(store, "_hydrated_views", []))
    mounted, cfg = list[str](), dict[str, Any]()
    with suppress(Exception):
        cfg = store.read_config() or {}
    with nullcontext(con) if con is not None else closing(store.get_duckdb_cursor()) as tc:
        if store.sources_dir.is_dir():
            _hydrate_sources(tc, store.sources_dir, cfg, mounted)
        if store.cache_dir.is_dir():
            _hydrate_cache(tc, store.cache_dir, cfg, mounted, store)
        if store.pairs_dir.is_dir():
            _hydrate_pairs(tc, store.pairs_dir, cfg, mounted, store)
    store._hydrated_views = set(mounted)
    return mounted


def write_parquet_atomic(store: Any, query_sql: str, target_path: Path | str, *, con: duckdb.DuckDBPyConnection | None = None, mount_view_as: str | None = None) -> int:
    if store.in_memory:
        with nullcontext(con) if con is not None else closing(store.get_duckdb_cursor()) as tc:
            if not mount_view_as:
                return 0
            q_mv = escape_identifier(mount_view_as)
            tmp_name = f"__fuse_tmp_{uuid.uuid4().hex[:12]}"
            q_tmp = escape_identifier(tmp_name)
            tc.execute(f"CREATE OR REPLACE TEMP TABLE {q_tmp} AS {query_sql}")
            try:
                drop_rel(tc, mount_view_as)
                tc.execute(f"CREATE OR REPLACE TABLE {q_mv} AS {project_select_sql(tc, tmp_name)}")
            finally:
                drop_rel(tc, tmp_name)
            cnt = int((tc.execute(f"SELECT COUNT(*) FROM {q_mv}").fetchone() or [0])[0])
            store.update_table_count(mount_view_as, cnt)
            if hasattr(store, "_hydrated_views"):
                store._hydrated_views.add(mount_view_as) if isinstance(store._hydrated_views, set) else store._hydrated_views.append(mount_view_as)
            return cnt
    project_root = os.path.realpath(store.project_dir)
    raw_target = Path(target_path)
    if raw_target.drive and not raw_target.is_absolute():
        raise ValueError("Parquet output path must not use a drive-relative path.")
    target = raw_target if raw_target.is_absolute() else Path(project_root) / raw_target
    resolved_target = os.path.realpath(target)
    root_for_check = os.path.normcase(project_root)
    target_for_check = os.path.normcase(resolved_target)
    root_prefix = root_for_check if root_for_check.endswith(os.sep) else root_for_check + os.sep
    if not target_for_check.startswith(root_prefix):
        raise ValueError("Parquet output path must remain inside the project directory.")
    fp = Path(resolved_target)
    with nullcontext(con) if con is not None else closing(store.get_duckdb_cursor()) as tc:
        rows = copy_parquet_atomic(tc, query_sql, fp)
        if mount_view_as:
            _mount_view(tc, mount_view_as, f"SELECT * FROM read_parquet({sql_str(fp.resolve())})")
            store.update_table_count(mount_view_as, rows)
            if hasattr(store, "_hydrated_views"):
                store._hydrated_views.add(mount_view_as) if isinstance(store._hydrated_views, set) else store._hydrated_views.append(mount_view_as)
        return rows


def atomic_write_yaml(yaml_path: Path, config: dict[str, Any]) -> None:
    tmp = yaml_path.with_suffix(f".yaml.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        replace_atomic(tmp, yaml_path)
    finally:
        tmp.unlink(missing_ok=True)


def _new_meta(cfg: dict[str, Any]) -> Meta:
    return Meta(id=1, schema_version=CURRENT_SCHEMA_VERSION, fused_version="0.1.0", draft_config_json=cfg, stage_state_json=default_stage_state(), table_counts_json={})


def _read_yaml_dict(yaml_path: Path) -> dict[str, Any] | None:
    if not yaml_path.exists():
        return None
    with suppress(OSError, yaml.YAMLError), yaml_path.open(encoding="utf-8") as f:
        if isinstance(loaded := yaml.safe_load(f), dict):
            return loaded
    return None


def _seed_or_load_meta(store: Any, project_name: str) -> dict[str, Any]:  # noqa: C901  # ponytail: split when next touched
    def_cfg: dict[str, Any] = {"name": project_name, "description": "", "link_mode": "dedupe", "sources": [], "macros": [], "blocking": [], "comparisons": []}
    with store.get_sqlite_session() as s:
        if not (meta := s.get(Meta, 1)):
            cfg = (None if store.in_memory else _read_yaml_dict(store.yaml_path)) or def_cfg
            if "calibration" not in cfg:
                with suppress(Exception):
                    cfg = {**cfg, "calibration": asdict(store.governor.calibrate_hardware())}
                    if not store.in_memory and store.yaml_path.exists():
                        atomic_write_yaml(store.yaml_path, cfg)
            s.add(_new_meta(cfg))
            s.add(AuditLog(actor="system", action="project_created", target=project_name))
            return cfg
        cfg, dirty, yaml_dirty = dict(meta.draft_config_json or {}), False, False
        if not store.in_memory and (disk := _read_yaml_dict(store.yaml_path)) is not None:
            merged = dict(disk)
            if "calibration" not in merged and "calibration" in cfg:
                merged["calibration"] = cfg["calibration"]
                yaml_dirty = True
            if merged != cfg:
                cfg = merged
                meta.draft_config_json, dirty = cfg, True
        if "calibration" not in cfg:
            with suppress(Exception):
                cfg["calibration"] = asdict(store.governor.calibrate_hardware())
                meta.draft_config_json, dirty, yaml_dirty = cfg, True, True
        if not meta.stage_state_json:
            meta.stage_state_json, dirty = default_stage_state(), True
        if dirty:
            s.add(meta)
        if yaml_dirty and not store.in_memory and store.yaml_path.exists():
            with suppress(Exception):
                atomic_write_yaml(store.yaml_path, cfg)
        return cfg


@with_db_retry()
def _begin_immediate_uow(session: Session) -> None:
    session.execute(text("BEGIN IMMEDIATE"))


@with_db_retry(rollback_on_retry=False)
def _commit_uow(session: Session) -> None:
    session.commit()


class ProjectStore:
    def __init__(self, project_dir: Path | str, governor: MemoryGovernor | None = None, in_memory: bool = False) -> None:
        self.in_memory = in_memory or str(project_dir) == ":memory:"
        self._lock, self._sqlite_lock = threading.RLock(), threading.RLock()
        self._holds_lock = self._spills_cleaned = False
        self._hydrated_views: set[str] = set()
        mem, root = (Path(":memory:"), Path(":memory:") if self.in_memory else Path(project_dir).resolve())

        def sub(name: str) -> Path:
            return mem if self.in_memory else root / name

        self.project_dir, self.duckdb_path = root, mem
        self.lock_path, self.yaml_path = sub(".fuse.lock"), sub("project.yaml")
        self.sqlite_path, self.sqlite_backup_path = sub("project.sqlite"), sub("project.sqlite.bak")
        self.sources_dir, self.cache_dir, self.temp_dir = sub("sources"), sub("cache"), sub("temp")
        self.pairs_dir, self.models_dir = sub("pairs"), sub("models")
        self.libraries_dir, self.exports_dir, self.logs_dir = (sub("libraries"), sub("exports"), sub("logs"))
        if governor is not None:
            self.governor = governor
        else:
            mem_lim: int | None = None
            threads: int | None = None
            if not self.in_memory and self.yaml_path.exists():
                with suppress(Exception), self.yaml_path.open(encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
                    if cfg.get("governor_memory_limit_mb") is not None:
                        mem_lim = int(cfg["governor_memory_limit_mb"]) * 1024**2
                    threads = cfg.get("governor_threads")
            self.governor = MemoryGovernor(override_mem_limit=mem_lim, override_threads=threads)
        self._sqlite_engine: Engine | None = None
        self._session_factory: sessionmaker[Session] | None = None
        self._duckdb_con: duckdb.DuckDBPyConnection | None = None
        self._table_counts_cache: dict[str, int] = {}
        self._config_cache: tuple[int, int, dict[str, Any]] | None = None

    def __enter__(self) -> ProjectStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def holds_lock(self) -> bool:
        return self._holds_lock

    @property
    def hydrated_views(self) -> frozenset[str]:
        return frozenset(self._hydrated_views)

    @property
    def is_closed(self) -> bool:
        return self._duckdb_con is None and self._sqlite_engine is None

    def acquire_lock(self, *, allow_reentrant: bool = True) -> None:
        acquire_project_lock(self, allow_reentrant=allow_reentrant)

    def clean_orphan_spills(self) -> None:
        clean_orphan_spills(self)

    def initialize_layout(self, project_name: str = "Untitled Project") -> None:
        had_lock = self._holds_lock
        if not self.in_memory:
            self.acquire_lock(allow_reentrant=True)
        try:
            if not self.in_memory:
                dirs = (self.sources_dir, self.cache_dir, self.temp_dir, self.pairs_dir)
                for d in (*dirs, self.models_dir, self.libraries_dir, self.exports_dir, self.logs_dir):
                    d.mkdir(parents=True, exist_ok=True)
                if not self._spills_cleaned:
                    self.clean_orphan_spills()
            run_migrations(self.get_sqlite_engine(), None if self.in_memory else self.sqlite_path)
            cfg = _seed_or_load_meta(self, project_name)
            if not self.in_memory and not self.yaml_path.exists():
                self.write_config(cfg)
        except Exception:
            if not had_lock:
                release_project_lock(self)
            raise

    @classmethod
    def open_project(cls, project_dir: Path | str, *, project_name: str | None = None, hydrate: bool = True, allow_reentrant_lock: bool = True) -> ProjectStore:
        store = cls(project_dir)
        try:
            if not store.in_memory:
                store.acquire_lock(allow_reentrant=allow_reentrant_lock)
            store.initialize_layout(project_name=project_name) if project_name else store.initialize_layout()
            if hydrate:
                store.hydrate_views()
        except Exception:
            store.close()
            raise
        return store

    def get_sqlite_engine(self) -> Engine:
        with self._lock:
            if self._sqlite_engine is None:
                self._sqlite_engine = create_sqlite_engine(self.sqlite_path)
                self._session_factory = create_session_factory(self._sqlite_engine)
            return self._sqlite_engine

    @contextmanager
    def get_sqlite_session(self) -> Generator[Session, None, None]:
        with self._sqlite_lock if self.in_memory else nullcontext():
            if self._session_factory is None:
                self.get_sqlite_engine()
            assert self._session_factory is not None  # noqa: S101
            s = self._session_factory()
            try:
                yield s
                s.commit()
            except Exception:
                s.rollback()
                raise
            finally:
                s.close()

    @contextmanager
    def uow(self) -> Generator[Session, None, None]:
        with self._sqlite_lock:
            if self._session_factory is None:
                self.get_sqlite_engine()
            assert self._session_factory is not None  # noqa: S101
            s = self._session_factory()
            try:
                _begin_immediate_uow(s)
                yield s
                _commit_uow(s)
            except Exception:
                s.rollback()
                raise
            finally:
                s.close()

    def run_in_transaction(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        @with_db_retry()
        def _exec() -> Any:
            with self.get_sqlite_session() as s:
                return fn(s, *args, **kwargs)

        return _exec()

    def backup_sqlite(self) -> Path | None:
        if self.in_memory:
            return None
        backup_sqlite(self.get_sqlite_engine(), self.sqlite_backup_path)
        return self.sqlite_backup_path

    def apply_governor_limits(self, con: duckdb.DuckDBPyConnection | None = None, estimated_spill_bytes: int = 0) -> None:
        apply_governor_limits(self, con=con, estimated_spill_bytes=estimated_spill_bytes)

    def get_duckdb_connection(self) -> duckdb.DuckDBPyConnection:
        with self._lock:
            if self._duckdb_con is None:
                if not self.in_memory and not self._spills_cleaned:
                    self.clean_orphan_spills()
                con = duckdb.connect(":memory:")
                try:
                    self.apply_governor_limits(con)
                    load_bundled_extensions(con)
                    try:
                        register_phonetic_udfs(con)
                    except Exception as exc:
                        logger.warning("Failed to register phonetic UDFs: %s", exc)
                        register_nfkc_udf(con)
                    with suppress(Exception):
                        register_sql_macros(con)
                except Exception:
                    with suppress(Exception):
                        con.close()
                    raise
                self._duckdb_con = con
                if not self.in_memory:
                    with suppress(Exception):
                        self._hydrated_views = set(self.hydrate_views(con))
            return self._duckdb_con

    def get_duckdb_cursor(self) -> duckdb.DuckDBPyConnection:
        con = self.get_duckdb_connection()
        with self._lock:
            return con.cursor()

    def hydrate_views(self, con: duckdb.DuckDBPyConnection | None = None) -> list[str]:
        return hydrate_views(self, con)

    def write_parquet_atomic(self, query_sql: str, target_path: Path | str, *, con: duckdb.DuckDBPyConnection | None = None, mount_view_as: str | None = None) -> int:
        return write_parquet_atomic(self, query_sql, target_path, con=con, mount_view_as=mount_view_as)

    def get_active_or_latest_model(self, version: str | int | None = None) -> ModelVersion | None:
        with suppress(Exception), self.get_sqlite_session() as s:
            vs = str(version) if version is not None else ""
            mv = (s.get(ModelVersion, canonical_model_version_id(vs)) or s.get(ModelVersion, vs)) if vs else None
            return mv or s.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True))) or s.scalar(select(ModelVersion).order_by(ModelVersion.created_at.desc()))
        return None

    def update_table_count(self, table_name: str, row_count: int) -> None:
        @with_db_retry()
        def _save() -> None:
            with self.get_sqlite_session() as s:
                if (meta := s.get(Meta, 1)) is not None:
                    counts = dict(meta.table_counts_json or {})
                    if counts.get(table_name) != row_count:
                        counts[table_name] = int(row_count)
                        meta.table_counts_json, meta.updated_at = counts, _utc_now()
                        s.add(meta)

        with self._lock:
            if self._table_counts_cache.get(table_name) != row_count:
                with suppress(Exception):
                    _save()
                    self._table_counts_cache[table_name] = int(row_count)

    set_table_count = update_table_count

    def clear_table_counts(self, *table_names: str) -> None:
        if not table_names:
            return

        @with_db_retry()
        def _clear() -> None:
            with self.get_sqlite_session() as s:
                if (meta := s.get(Meta, 1)) is not None and isinstance(meta.table_counts_json, dict):
                    counts = dict(meta.table_counts_json)
                    if any(k in counts for k in table_names):
                        for k in table_names:
                            counts.pop(k, None)
                        meta.table_counts_json, meta.updated_at = counts, _utc_now()
                        s.add(meta)

        with self._lock:
            for k in table_names:
                self._table_counts_cache.pop(k, None)
            with suppress(Exception):
                _clear()

    def get_table_counts(self) -> dict[str, int]:
        with self._lock:
            counts: dict[str, int] = {}
            with suppress(Exception), self.get_sqlite_session() as s:
                if (meta := s.get(Meta, 1)) and isinstance(meta.table_counts_json, dict):
                    counts.update({k: int(v) for k, v in meta.table_counts_json.items()})
            counts.update(self._table_counts_cache)
            return counts

    def get_table_count(self, table_name: str) -> int | None:
        with self._lock:
            if table_name in self._table_counts_cache:
                return int(self._table_counts_cache[table_name])
            if (val := self.get_table_counts().get(table_name)) is not None:
                self._table_counts_cache[table_name] = int(val)
            return val

    def get_stage_state(self) -> dict[str, dict[str, Any]]:
        with self.get_sqlite_session() as s:
            return StalenessGraph.ensure_initialized(m.stage_state_json if (m := s.get(Meta, 1)) else None)

    @with_db_retry()
    def _mutate_stages(self, fn: Callable[[Any], dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
        with self.get_sqlite_session() as s:
            meta = s.get(Meta, 1)
            updated = fn(meta.stage_state_json if meta else None)
            if meta is not None:
                meta.stage_state_json, meta.updated_at = updated, _utc_now()
                s.add(meta)
            return updated

    def mark_stage_done(self, stage: StageName, *, invalidate_downstream: bool = False, reason: str | None = None) -> dict[str, dict[str, Any]]:
        return self._mutate_stages(lambda c: StalenessGraph.mark_stage_done(c, stage, invalidate_downstream=invalidate_downstream, reason=reason))

    def invalidate_downstream_stages(self, edited_stage: StageName, *, reason: str | None = None) -> dict[str, dict[str, Any]]:
        return self._mutate_stages(lambda c: StalenessGraph.invalidate_downstream(c, edited_stage, reason=reason))

    def invalidate_normalization_artifacts(self, *, reason: str | None = None) -> dict[str, dict[str, Any]]:
        norm_names = {f"norm_{s['name']}" for s in (self.read_config().get("sources") or []) if isinstance(s, dict) and s.get("name")}
        if not self.in_memory and self.cache_dir.is_dir():
            for pq_f in self.cache_dir.glob("norm_*.parquet"):
                norm_names.add(pq_f.stem)
                with suppress(OSError):
                    pq_f.unlink(missing_ok=True)
        if self._duckdb_con is not None:
            with suppress(Exception), closing(self.get_duckdb_cursor()) as cur:
                rows = cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' AND starts_with(table_name, 'norm_')").fetchall()
                norm_names.update(str(r[0]) for r in rows)
                for nt in norm_names:
                    drop_rel(cur, nt)
                invalidate_tf_cache(cur, None if self.in_memory else self.cache_dir)
        elif not self.in_memory and self.cache_dir.is_dir():
            for tf_f in self.cache_dir.glob("tf_*.parquet"):
                with suppress(OSError):
                    tf_f.unlink(missing_ok=True)
        with self._lock:
            self._hydrated_views.difference_update(norm_names)
        if norm_names:
            self.clear_table_counts(*sorted(norm_names))
        return self.invalidate_downstream_stages("ingest", reason=reason or DEFAULT_STALE_REASONS["normalize"])

    def read_config(self) -> dict[str, Any]:
        with self._lock:
            if not self.in_memory:
                try:
                    st = self.yaml_path.stat()
                except OSError:
                    self._config_cache = None
                else:
                    if self._config_cache is not None and self._config_cache[0] == st.st_mtime_ns and self._config_cache[1] == st.st_size:
                        return copy.deepcopy(self._config_cache[2])
                    if (loaded := _read_yaml_dict(self.yaml_path)) is not None:
                        self._config_cache = (st.st_mtime_ns, st.st_size, copy.deepcopy(loaded))
                        return loaded
                    self._config_cache = None
            with self.get_sqlite_session() as s:
                return copy.deepcopy(dict(m.draft_config_json)) if (m := s.get(Meta, 1)) and isinstance(m.draft_config_json, dict) else {}

    def write_config(self, config: dict[str, Any]) -> None:
        @with_db_retry()
        def _save() -> None:
            with self.get_sqlite_session() as s:
                if meta := s.get(Meta, 1):
                    meta.draft_config_json, meta.updated_at = config, _utc_now()
                    s.add(meta)
                else:
                    s.add(_new_meta(config))

        with self._lock:
            self._config_cache = None
            if not self.in_memory:
                atomic_write_yaml(self.yaml_path, config)
            _save()
            if not self.in_memory:
                with suppress(OSError):
                    st = self.yaml_path.stat()
                    self._config_cache = (st.st_mtime_ns, st.st_size, copy.deepcopy(config))

    def close(self) -> None:
        with self._lock:
            self._config_cache = None
            if self._duckdb_con is not None:
                with suppress(Exception):
                    self._duckdb_con.close()
                self._duckdb_con = None
            if self._sqlite_engine is not None:
                with suppress(Exception):
                    self._sqlite_engine.dispose()
                self._sqlite_engine = self._session_factory = None
            release_project_lock(self)
