"""Pytest root configuration and shared isolated fixtures for FUSE engine tests."""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import types
from contextlib import closing, suppress
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeVar, Union, cast, get_args, get_origin

import duckdb
import pytest
from httpx import ASGITransport, AsyncClient
from hypothesis import Phase
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st
from pydantic import JsonValue
from sqlalchemy.orm import Session

from fused_engine import schemas as _fused_schemas
from fused_engine.api.deps import get_optional_store, set_active_store
from fused_engine.app import create_app
from fused_engine.cache import invalidate_cache_sync
from fused_engine.jobs.events import event_bus
from fused_engine.jobs.manager import job_manager
from fused_engine.schemas import FuseBaseModel
from fused_engine.sqlutil import resolve_resources_dir, sql_str
from fused_engine.storage import locking as locking_mod
from fused_engine.storage.database import create_sqlite_engine, init_db
from fused_engine.storage.store import ProjectStore, duckdb_platform_dir

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Generator

    from fastapi import FastAPI
    from sqlalchemy import Engine

_DEFAULT_TEST_TOKEN = "pytest-default-fused-token"
_ORIG_DUCKDB_CONNECT = duckdb.connect
_ORIG_APPLY_GOVERNOR_LIMITS = ProjectStore.apply_governor_limits


def _mutation_duckdb_thread_cap() -> int | None:
    raw = (os.environ.get("FUSE_MUTATION_DUCKDB_THREADS") or "").strip()
    if raw.isascii() and raw.isdigit() and (val := int(raw)) >= 1:
        return val
    return None


def _apply_thread_cap_to_config(cfg: dict[str, Any], cap: int) -> dict[str, Any]:
    existing = cfg.get("threads")
    if isinstance(existing, int) and not isinstance(existing, bool) and existing >= 1:
        cfg["threads"] = min(existing, cap)
    else:
        cfg["threads"] = cap
    return cfg


def _capped_duckdb_connect(*args: Any, **kwargs: Any) -> duckdb.DuckDBPyConnection:
    cap = _mutation_duckdb_thread_cap()
    if cap is None:
        return _ORIG_DUCKDB_CONNECT(*args, **kwargs)
    call_args = list(args)
    if len(call_args) >= 3:
        call_args[2] = _apply_thread_cap_to_config(dict(call_args[2] or {}), cap)
        return _ORIG_DUCKDB_CONNECT(*call_args, **kwargs)
    merged_kw = {**kwargs, "config": _apply_thread_cap_to_config(dict(kwargs.get("config") or {}), cap)}
    return _ORIG_DUCKDB_CONNECT(*call_args, **merged_kw)


def _capped_apply_governor_limits(
    store: ProjectStore, con: duckdb.DuckDBPyConnection | None = None, estimated_spill_bytes: int = 0
) -> None:
    _ORIG_APPLY_GOVERNOR_LIMITS(store, con=con, estimated_spill_bytes=estimated_spill_bytes)
    cap = _mutation_duckdb_thread_cap()
    if cap is None or (con is None and store._duckdb_con is None):
        return
    eff_threads = max(1, min(int(store.governor.calculate_threads()), cap))
    if con is not None:
        con.execute(f"SET threads = {eff_threads};")
        return
    with closing(store.get_duckdb_cursor()) as tc:
        tc.execute(f"SET threads = {eff_threads};")


duckdb.connect = _capped_duckdb_connect
ProjectStore.apply_governor_limits = _capped_apply_governor_limits  # type: ignore[assignment,method-assign]


def _register_hypothesis_profiles() -> None:
    hyp_settings.register_profile("dev", max_examples=50, deadline=None)
    hyp_settings.register_profile("ci", max_examples=200, deadline=None, derandomize=True)
    hyp_settings.register_profile("nightly", max_examples=1000, deadline=None)
    hyp_settings.register_profile(
        "mutate",
        max_examples=5,
        deadline=None,
        derandomize=True,
        database=None,
        phases=(Phase.explicit, Phase.generate),
    )
    default_profile = "ci" if os.environ.get("CI") else "dev"
    hyp_settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", default_profile))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("HYPOTHESIS_PROFILE") != "mutate":
        return
    kept, deselected = [], []
    for item in items:
        if (
            "monte_carlo" in item.name
            or "mc_coverage" in item.name
            or item.name == "test_static_splink_compat_scanner_and_repo_hygiene_tools"
        ):
            deselected.append(item)
        else:
            kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


_register_hypothesis_profiles()


def capped_examples(cap: int) -> int:
    """Cap per-test max_examples to the active Hypothesis profile so mutate/dev profiles stay fast."""
    default_max = hyp_settings.default.max_examples if hyp_settings.default is not None else 50
    return min(cap, default_max)


_JSON_VALUE_STRATEGY: st.SearchStrategy[Any] = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(-1000, 1000)
    | st.floats(allow_nan=False, allow_infinity=False, width=32)
    | st.text(max_size=16),
    lambda ch: st.lists(ch, max_size=3) | st.dictionaries(st.text(max_size=8), ch, max_size=3),
    max_leaves=6,
)


def _num_attr(item: Any, attr: str) -> float | None:
    raw = getattr(item, attr, None)
    return float(raw) if isinstance(raw, (int, float)) else None


def _int_attr(item: Any, attr: str) -> int | None:
    raw = getattr(item, attr, None)
    return int(raw) if isinstance(raw, (int, float)) else None


def _int_bounds(metadata: tuple[Any, ...]) -> tuple[int | None, int | None]:
    min_vals: list[int] = []
    max_vals: list[int] = []
    for item in metadata:
        if (ge := _int_attr(item, "ge")) is not None:
            min_vals.append(ge)
        if (gt := _int_attr(item, "gt")) is not None:
            min_vals.append(gt + 1)
        if (le := _int_attr(item, "le")) is not None:
            max_vals.append(le)
        if (lt := _int_attr(item, "lt")) is not None:
            max_vals.append(lt - 1)
    lo = max(min_vals) if min_vals else None
    hi = min(max_vals) if max_vals else None
    return lo, hi


def _int_strategy(metadata: tuple[Any, ...]) -> st.SearchStrategy[int]:
    lo, hi = _int_bounds(metadata)
    if lo is None and hi is None:
        return st.integers(-1000, 1000)
    if lo is not None and hi is None:
        return st.integers(min_value=lo, max_value=lo + 1000)
    if lo is None and hi is not None:
        return st.integers(min_value=hi - 1000, max_value=hi)
    assert lo is not None
    assert hi is not None
    return st.integers(min_value=lo, max_value=hi)


def _float_strategy(metadata: tuple[Any, ...]) -> st.SearchStrategy[float]:
    min_val: float | None = None
    exclude_min = False
    max_val: float | None = None
    exclude_max = False
    for item in metadata:
        if (v := _num_attr(item, "ge")) is not None and (min_val is None or v > min_val):
            min_val, exclude_min = v, False
        if (v := _num_attr(item, "gt")) is not None and (
            min_val is None or v > min_val or (v == min_val and not exclude_min)
        ):
            min_val, exclude_min = v, True
        if (v := _num_attr(item, "le")) is not None and (max_val is None or v < max_val):
            max_val, exclude_max = v, False
        if (v := _num_attr(item, "lt")) is not None and (
            max_val is None or v < max_val or (v == max_val and not exclude_max)
        ):
            max_val, exclude_max = v, True
    if min_val is None:
        min_val = -1000.0 if max_val is None else min(-1000.0, max_val - 1000.0)
    if max_val is None:
        max_val = max(1000.0, min_val + 1000.0)
    return st.floats(
        min_value=min_val,
        max_value=max_val,
        exclude_min=exclude_min,
        exclude_max=exclude_max,
        allow_nan=False,
        allow_infinity=False,
    )


def _len_bounds(metadata: tuple[Any, ...]) -> tuple[int, int | None]:
    min_lens = [ml for item in metadata if (ml := _int_attr(item, "min_length")) is not None]
    max_lens = [xl for item in metadata if (xl := _int_attr(item, "max_length")) is not None]
    return (max(min_lens) if min_lens else 0), (min(max_lens) if max_lens else None)


def _str_strategy(metadata: tuple[Any, ...]) -> st.SearchStrategy[str]:
    lo, hi = _len_bounds(metadata)
    patterns = [str(pat) for item in metadata if (pat := getattr(item, "pattern", None)) is not None]
    if patterns:
        strat = st.from_regex(patterns[0], fullmatch=True)
        return (
            strat.filter(lambda s: len(s) >= lo and (hi is None or len(s) <= hi)) if lo > 0 or hi is not None else strat
        )
    capped_hi = min(hi, max(lo, 24)) if hi is not None else max(lo, 16)
    return st.text(min_size=lo, max_size=capped_hi)


def _collection_bounds(metadata: tuple[Any, ...]) -> tuple[int, int]:
    lo, hi_raw = _len_bounds(metadata)
    hi = min(hi_raw, max(lo, 4)) if hi_raw is not None else max(lo, 3)
    return lo, hi


def _is_collection_origin(target: Any) -> bool:
    if target in (list, tuple, set, frozenset, dict):
        return True
    return isinstance(target, type) and issubclass(target, (list, tuple, set, frozenset, dict))


def _unwrap_alias_or_special(ann: Any, metadata: tuple[Any, ...]) -> st.SearchStrategy[Any] | None:
    if get_origin(ann) is Annotated:
        args = get_args(ann)
        return _strategy_for_annotation(args[0], (*metadata, *args[1:]))
    if ann is Any or ann is JsonValue or isinstance(ann, TypeVar):
        return _JSON_VALUE_STRATEGY
    if getattr(type(ann), "__name__", "") == "TypeAliasType":
        if getattr(ann, "__name__", "") == "JsonValue":
            return _JSON_VALUE_STRATEGY
        return _strategy_for_annotation(ann.__value__, metadata)
    return None


def _strategy_for_annotation(ann: Any, metadata: tuple[Any, ...]) -> st.SearchStrategy[Any]:
    if (unwrapped := _unwrap_alias_or_special(ann, metadata)) is not None:
        return unwrapped
    origin = get_origin(ann)
    args = get_args(ann)
    if origin in (Union, types.UnionType):
        return st.one_of([st.none() if arg is type(None) else _strategy_for_annotation(arg, metadata) for arg in args])
    if origin is Literal:
        return st.sampled_from(args)
    if _is_collection_origin(origin):
        return _collection_strategy(origin, args, metadata)
    if _is_collection_origin(ann):
        return _collection_strategy(ann, (), metadata)
    if isinstance(origin, type) and origin.__name__ in ("Sequence", "Mapping"):
        return _collection_strategy(list if origin.__name__ == "Sequence" else dict, args, metadata)
    return _scalar_or_model_strategy(ann, metadata)


def _collection_strategy(origin: Any, args: tuple[Any, ...], metadata: tuple[Any, ...]) -> st.SearchStrategy[Any]:
    lo, hi = _collection_bounds(metadata)
    if origin is dict or (isinstance(origin, type) and issubclass(origin, dict)):
        k_strat = _strategy_for_annotation(args[0], ()) if len(args) >= 1 else st.text(max_size=8)
        v_strat = _strategy_for_annotation(args[1], ()) if len(args) >= 2 else _JSON_VALUE_STRATEGY
        return st.dictionaries(k_strat, v_strat, min_size=lo, max_size=hi)
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return st.lists(_strategy_for_annotation(args[0], ()), min_size=lo, max_size=hi).map(tuple)
        if args:
            return st.tuples(*(_strategy_for_annotation(a, ()) for a in args))
        return st.lists(_JSON_VALUE_STRATEGY, min_size=lo, max_size=hi).map(tuple)
    elem_strat = _strategy_for_annotation(args[0], ()) if args else _JSON_VALUE_STRATEGY
    if origin in (set, frozenset):
        strat = st.sets(elem_strat, min_size=lo, max_size=hi)
        return strat.map(frozenset) if origin is frozenset else strat
    return st.lists(elem_strat, min_size=lo, max_size=hi)


def _deferred_model_strategy(model_cls: type[FuseBaseModel]) -> st.SearchStrategy[Any]:
    def _build() -> st.SearchStrategy[Any]:
        return _build_fuse_model_strategy(model_cls)

    return st.deferred(_build)


_SCALAR_STRATEGIES: dict[Any, Callable[[tuple[Any, ...]], st.SearchStrategy[Any]]] = {
    type(None): lambda _m: st.none(),
    bool: lambda _m: st.booleans(),
    int: _int_strategy,
    float: _float_strategy,
    str: _str_strategy,
    datetime: lambda _m: st.datetimes(timezones=st.just(UTC)),
}


def _scalar_or_model_strategy(ann: Any, metadata: tuple[Any, ...]) -> st.SearchStrategy[Any]:
    if (builder := _SCALAR_STRATEGIES.get(ann)) is not None:
        return builder(metadata)
    if isinstance(ann, type) and issubclass(ann, FuseBaseModel):
        return _deferred_model_strategy(ann)
    if isinstance(ann, type) and issubclass(ann, Enum):
        return st.sampled_from(list(ann))
    return st.from_type(ann)


def _build_fuse_model_strategy(cls: type[FuseBaseModel]) -> st.SearchStrategy[Any]:
    """Build a Hypothesis strategy directly from Pydantic `cls.model_fields` (safe for default_factory)."""
    field_strategies: dict[str, st.SearchStrategy[Any]] = {}
    for fname, finfo in cls.model_fields.items():
        ann = finfo.annotation if finfo.annotation is not None else Any
        field_strategies[fname] = _strategy_for_annotation(ann, tuple(finfo.metadata))
    return st.builds(cls, **field_strategies)


def _auto_register_fuse_subclass(cls: type[FuseBaseModel], /, **kwargs: Any) -> None:
    super(FuseBaseModel, cls).__init_subclass__(**kwargs)
    if not getattr(cls, "__pydantic_generic_metadata__", {}).get("args"):
        st.register_type_strategy(cls, _build_fuse_model_strategy)


def _register_fuse_model_strategies() -> None:
    st.register_type_strategy(cast("Any", JsonValue), _JSON_VALUE_STRATEGY)
    st.register_type_strategy(FuseBaseModel, _build_fuse_model_strategy)
    FuseBaseModel.__init_subclass__ = classmethod(_auto_register_fuse_subclass)  # type: ignore[assignment,method-assign]
    pending: list[type[FuseBaseModel]] = [*FuseBaseModel.__subclasses__()]
    seen: set[type[FuseBaseModel]] = {FuseBaseModel}
    while pending:
        subcls = pending.pop()
        if subcls in seen:
            continue
        seen.add(subcls)
        if not getattr(subcls, "__pydantic_generic_metadata__", {}).get("args"):
            st.register_type_strategy(subcls, _build_fuse_model_strategy)
        pending.extend(subcls.__subclasses__())


_ = _fused_schemas
_register_fuse_model_strategies()


def _release_leaked_test_locks(locks_before: set[Path]) -> None:
    """Release any in-process .fuse.lock handles acquired during a test whose ProjectStore was not closed."""
    with locking_mod._PROCESS_LOCKS_GUARD:
        for path in [p for p in locking_mod._PROCESS_LOCKS if p not in locks_before]:
            if (lk := locking_mod._PROCESS_LOCKS.pop(path, None)) is not None:
                with suppress(Exception):
                    lk.release()


@pytest.fixture(autouse=True)
def isolate_engine_test_state() -> Generator[None, None, None]:
    """Isolate cache, active store, background jobs, default auth token, and guard against repo DB leaks."""
    engine_dir = Path(__file__).resolve().parent.parent
    repo_root = engine_dir.parent
    with locking_mod._PROCESS_LOCKS_GUARD:
        locks_before = set(locking_mod._PROCESS_LOCKS)
    with pytest.MonkeyPatch.context() as mp:
        if not (os.environ.get("FUSED_TOKEN") or "").strip():
            mp.setenv("FUSED_TOKEN", _DEFAULT_TEST_TOKEN)
        invalidate_cache_sync()
        try:
            yield
        finally:
            job_manager.shutdown()
            if (leftover := get_optional_store()) is not None:
                with suppress(Exception):
                    leftover.close()
            set_active_store(None)
            _release_leaked_test_locks(locks_before)
            invalidate_cache_sync()
            for folder in (engine_dir, repo_root):
                leaked = [
                    p for p in folder.iterdir() if p.name.endswith((".duckdb", ".duckdb.wal", ".sqlite", ".parquet"))
                ]
                assert not leaked, f"Database leakage detected in {folder}: {leaked}"


@pytest.fixture
def sqlite_mem_engine() -> Generator[Engine, None, None]:
    """Provide an initialized in-memory SQLite engine with tables and views."""
    engine = create_sqlite_engine(":memory:")
    init_db(engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def sqlite_mem_session(sqlite_mem_engine: Engine) -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session on an in-memory database."""
    with Session(sqlite_mem_engine) as session:
        yield session


@pytest.fixture
def ephemeral_duckdb_con() -> Generator[duckdb.DuckDBPyConnection, None, None]:
    """Provide an isolated in-memory DuckDB connection pointed at bundled offline extensions."""
    con = duckdb.connect(":memory:")
    con.execute("PRAGMA autoinstall_known_extensions=false; PRAGMA autoload_known_extensions=false;")
    ext_root = resolve_resources_dir() / "duckdb_extensions"
    plat_dir = ext_root / f"v{duckdb.__version__}" / duckdb_platform_dir()
    if (ext_env := os.environ.get("FUSE_DUCKDB_EXTENSIONS_DIR", "").strip()) and not plat_dir.is_dir():
        ext_root = Path(ext_env).expanduser()
    if ext_root.is_dir():
        con.execute(f"SET extension_directory = {sql_str(ext_root)};")
    try:
        yield con
    finally:
        con.close()


@pytest.fixture
def temp_project_dir(tmp_path: Path) -> Path:
    """Provide an isolated temporary directory for ProjectStore testing."""
    proj_dir = tmp_path / "test_project"
    proj_dir.mkdir(parents=True, exist_ok=True)
    return proj_dir


@pytest.fixture(scope="session")
def _template_project_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Pre-initialized template project directory cloned per test to avoid repeating DDL/migrations."""
    tpl_dir = tmp_path_factory.mktemp("project_template")
    store = ProjectStore(tpl_dir)
    store.initialize_layout("Test Project")
    store.close()
    return tpl_dir


@pytest.fixture
def temp_project_store(temp_project_dir: Path, _template_project_dir: Path) -> Generator[ProjectStore, None, None]:
    """Provide an initialized file-backed ProjectStore inside a temporary directory."""
    store = ProjectStore(temp_project_dir)
    shutil.copytree(
        _template_project_dir,
        temp_project_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".fuse.lock", "*.sqlite-wal", "*.sqlite-shm"),
    )
    store.acquire_lock(allow_reentrant=True)
    store.clean_orphan_spills()
    store.get_sqlite_engine()
    try:
        yield store
    finally:
        store.close()


@pytest.fixture
def clean_env_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Safely isolate the FUSED_TOKEN environment variable across tests."""
    original_token = (os.environ.get("FUSED_TOKEN") or "").strip() or _DEFAULT_TEST_TOKEN
    monkeypatch.setenv("FUSED_TOKEN", original_token)


@pytest.fixture
def dynamic_port() -> int:
    """Provide a dynamically allocated free port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="session")
def _shared_app() -> FastAPI:
    """Session-scoped FastAPI app so routers and middleware are constructed once per worker."""
    return create_app(defer_warmup=False)


@pytest.fixture
def app(_shared_app: FastAPI, temp_project_store: ProjectStore) -> Generator[FastAPI, None, None]:
    """Canonical FastAPI app fixture wired to temporary ProjectStore with per-test state reset."""
    event_bus.reset()
    job_manager.reset()
    _shared_app.dependency_overrides.clear()
    _shared_app.state.warmup_error = None
    _shared_app.state.warmup_complete.set()
    _shared_app.state.shutdown_event = asyncio.Event()
    set_active_store(temp_project_store)
    try:
        yield _shared_app
    finally:
        _shared_app.dependency_overrides.clear()
        if (current := get_optional_store()) is not None and current is not temp_project_store:
            with suppress(Exception):
                current.close()
        set_active_store(None)


@pytest.fixture
async def client(app: FastAPI) -> AsyncGenerator[AsyncClient, None]:
    """Canonical AsyncClient for app targeting loopback Host with Bearer auth."""
    tok = (os.environ.get("FUSED_TOKEN") or "").strip() or _DEFAULT_TEST_TOKEN
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1", headers={"Authorization": f"Bearer {tok}"}
    ) as c:
        yield c
