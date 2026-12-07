import datetime
import decimal
import enum
import pathlib
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
from hashlib import blake2s
from inspect import Parameter, iscoroutinefunction, signature
from typing import Any, NoReturn, TypeVar, cast

from pydantic import BaseModel
from starlette.responses import Response as R


def _reject_mutation(*_args: Any, **_kwargs: Any) -> NoReturn:
    raise TypeError("Cached payload is read-only")


class _FrozenDict(dict[Any, Any]):
    """Read-only dict subclass natively serialized by orjson and pydantic_core without copy overhead."""

    _needs_thaw: bool = False

    def __init__(self, items: Any = (), *, needs_thaw: bool = False) -> None:
        super().__init__(items)
        self._needs_thaw = needs_thaw

    __setitem__ = _reject_mutation
    __delitem__ = _reject_mutation
    pop = _reject_mutation
    popitem = _reject_mutation
    clear = _reject_mutation
    update = _reject_mutation
    setdefault = _reject_mutation
    __ior__ = _reject_mutation

    def __copy__(self) -> dict[Any, Any]:
        return dict(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[Any, Any]:
        return {deepcopy(k, memo): deepcopy(v, memo) for k, v in self.items()}


class _FrozenList(list[Any]):
    """Read-only list subclass natively serialized by orjson and pydantic_core without copy overhead."""

    _needs_thaw: bool = False

    def __init__(self, items: Any = (), *, needs_thaw: bool = False) -> None:
        super().__init__(items)
        self._needs_thaw = needs_thaw

    __setitem__ = _reject_mutation
    __delitem__ = _reject_mutation
    append = _reject_mutation
    extend = _reject_mutation
    insert = _reject_mutation
    pop = _reject_mutation
    remove = _reject_mutation
    clear = _reject_mutation
    reverse = _reject_mutation
    sort = _reject_mutation
    __iadd__ = _reject_mutation
    __imul__ = _reject_mutation

    def __copy__(self) -> list[Any]:
        return list(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> list[Any]:
        return [deepcopy(v, memo) for v in self]


@dataclass(frozen=True, slots=True)
class _MutableBox:
    value: Any


_IMMUTABLE_PASSTHROUGH = (
    type(None),
    bool,
    int,
    float,
    str,
    bytes,
    frozenset,
    datetime.datetime,
    datetime.date,
    datetime.time,
    datetime.timedelta,
    decimal.Decimal,
    uuid.UUID,
    enum.Enum,
    pathlib.PurePath,
    _FrozenDict,
    _FrozenList,
)


def _value_needs_thaw(val: Any) -> bool:
    if isinstance(val, (BaseModel, _MutableBox)):
        return True
    if isinstance(val, (_FrozenDict, _FrozenList)):
        return val._needs_thaw
    return isinstance(val, tuple) and any(_value_needs_thaw(x) for x in val)


def _freeze_for_cache(val: Any) -> Any:
    if isinstance(val, _IMMUTABLE_PASSTHROUGH):
        return val
    if type(val) is dict:
        frozen_items = {k: _freeze_for_cache(v) for k, v in val.items()}
        return _FrozenDict(frozen_items, needs_thaw=any(_value_needs_thaw(v) for v in frozen_items.values()))
    if type(val) is list:
        frozen_list = [_freeze_for_cache(v) for v in val]
        return _FrozenList(frozen_list, needs_thaw=any(_value_needs_thaw(v) for v in frozen_list))
    if type(val) is tuple:
        return tuple(_freeze_for_cache(v) for v in val)
    if isinstance(val, BaseModel):
        frozen_fields = {k: _freeze_for_cache(v) for k, v in val.__dict__.items()}
        return type(val).model_construct(_fields_set=set(val.model_fields_set), **frozen_fields)
    return _MutableBox(deepcopy(val))


def _thaw_from_cache(val: Any) -> Any:
    if isinstance(val, _MutableBox):
        return deepcopy(val.value)
    if isinstance(val, BaseModel):
        thawed_fields = {k: _thaw_from_cache(v) for k, v in val.__dict__.items()}
        return type(val).model_construct(_fields_set=set(val.model_fields_set), **thawed_fields)
    if isinstance(val, _FrozenDict):
        if not val._needs_thaw:
            return val
        return _FrozenDict({k: _thaw_from_cache(v) for k, v in val.items()}, needs_thaw=True)
    if isinstance(val, _FrozenList):
        if not val._needs_thaw:
            return val
        return _FrozenList((_thaw_from_cache(x) for x in val), needs_thaw=True)
    if isinstance(val, tuple) and any(_value_needs_thaw(x) for x in val):
        return tuple(_thaw_from_cache(x) for x in val)
    return val


_F = TypeVar("_F", bound=Callable[..., Any])
_MAX_CACHE_SIZE = 256
_CACHE: OrderedDict[str, tuple[float, Any]] = OrderedDict()
_LOCK = threading.RLock()
_GEN: int = 0
_NS_GEN: dict[str, int] = {}
_PFX = "fused-cache"


def _normalize_key_value(v: Any) -> Any:
    if getattr(v, "in_memory", False) is True:
        return ("in_memory", id(v))
    x = getattr(v, "project_dir", v)
    return x.resolve() if hasattr(x, "resolve") else x


def fused_key_builder(func: Any, namespace: str = "", **kw: Any) -> str:
    it = [("", a) for a in kw.get("args", ())] + sorted(kw.get("kwargs", {}).items())
    ps = [("project_dir" if k == "store" else k, _normalize_key_value(v)) for k, v in it if k[:8] != "__fused_"]
    return f"{namespace}:{blake2s(f'{func.__module__}:{func.__name__}:{ps}'.encode()).hexdigest()}"


def get_cache_generation() -> tuple[int, int]:
    with _LOCK:
        return (_GEN, sum(_NS_GEN.values()))


def get_cache_size() -> int:
    with _LOCK:
        return len(_CACHE)


def _bind_cache_signature(fn: Callable[..., Any], wrapper: Any) -> Any:
    p = Parameter("__fused_cache_response", Parameter.KEYWORD_ONLY, default=None, annotation=R)
    s = signature(fn)
    params = [param for param in s.parameters.values() if param.name != "__fused_cache_response"]
    var_kw_idx = next((i for i, param in enumerate(params) if param.kind == Parameter.VAR_KEYWORD), None)
    if var_kw_idx is not None:
        params.insert(var_kw_idx, p)
    else:
        params.append(p)
    wrapper.__signature__ = s.replace(parameters=params)
    return wrapper


def invalidate_cache_sync(namespace: str | None = None) -> int:
    global _GEN
    ns = (namespace or "").removeprefix(f"{_PFX}:")
    with _LOCK:
        if not ns or ns == _PFX:
            _GEN += 1
            _NS_GEN.clear()
            n = len(_CACHE)
            _CACHE.clear()
            return n
        _NS_GEN[ns] = _NS_GEN.get(ns, 0) + 1
        pf = (f"{_PFX}:{ns}:", f"{ns}:")
        return len([_CACHE.pop(k) for k in list(_CACHE) if k.startswith(pf)])


def _cache_lookup(kb: Any, ns: str, fn: Any, a: tuple[Any, ...], kw: dict[str, Any]) -> tuple[str, int, int, bool, Any]:
    r = getattr(kw.pop("__fused_cache_response", None), "headers", {})
    k = f"{_PFX}:{kb(fn, namespace=ns, args=a, kwargs=kw)}"
    with _LOCK:
        gen = _GEN
        ns_gen = _NS_GEN.get(ns, 0)
        e = _CACHE.get(k)
        if e is not None and time.monotonic() < e[0]:
            _CACHE.move_to_end(k)
            r["x-fuse-cache"] = r["x-fastapi-cache"] = "HIT"
            return k, gen, ns_gen, True, _thaw_from_cache(e[1])
        _CACHE.pop(k, None)
    r["x-fuse-cache"] = r["x-fastapi-cache"] = "MISS"
    return k, gen, ns_gen, False, None


def _cache_store(ns: str, expire: Any, k: str, gen: int, ns_gen: int, val: Any) -> Any:
    with _LOCK:
        if gen == _GEN and ns_gen == _NS_GEN.get(ns, 0):
            _CACHE[k] = (time.monotonic() + expire if expire is not None else float("inf"), _freeze_for_cache(val))
            _CACHE.move_to_end(k)
            while len(_CACHE) > _MAX_CACHE_SIZE:
                _CACHE.popitem(last=False)
    return val


def cache(expire: Any = None, key_builder: Any = None, namespace: str = "") -> Callable[[_F], _F]:
    ns = (namespace or "").removeprefix(f"{_PFX}:")
    kb = key_builder or fused_key_builder

    def dec(fn: _F) -> _F:
        @wraps(fn)
        async def async_sw(*a: Any, **kw: Any) -> Any:
            k, gen, ns_gen, hit, cached = _cache_lookup(kb, ns, fn, a, kw)
            return cached if hit else _cache_store(ns, expire, k, gen, ns_gen, await fn(*a, **kw))

        @wraps(fn)
        def sw(*a: Any, **kw: Any) -> Any:
            k, gen, ns_gen, hit, cached = _cache_lookup(kb, ns, fn, a, kw)
            return cached if hit else _cache_store(ns, expire, k, gen, ns_gen, fn(*a, **kw))

        return cast("_F", _bind_cache_signature(fn, async_sw if iscoroutinefunction(fn) else sw))

    return dec
