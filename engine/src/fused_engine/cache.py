import threading
import time
from collections.abc import Callable
from copy import deepcopy
from functools import wraps
from hashlib import blake2s
from inspect import Parameter, iscoroutinefunction, signature
from typing import Any, TypeVar, cast

from cachetools import LRUCache
from starlette.responses import Response as R

_F = TypeVar("_F", bound=Callable[..., Any])
_CACHE: LRUCache[str, tuple[float, Any]] = LRUCache(256)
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


def cache(expire: Any = None, key_builder: Any = None, namespace: str = "") -> Callable[[_F], _F]:
    ns = (namespace or "").removeprefix(f"{_PFX}:")
    kb = key_builder or fused_key_builder

    def _lookup(fn: Any, a: tuple[Any, ...], kw: dict[str, Any]) -> tuple[str, int, int, bool, Any]:
        r = getattr(kw.pop("__fused_cache_response", None), "headers", {})
        k = f"{_PFX}:{kb(fn, namespace=namespace, args=a, kwargs=kw)}"
        with _LOCK:
            gen, ns_gen = _GEN, _NS_GEN.get(ns, 0)
            e = _CACHE.get(k)
            if e is not None and time.monotonic() < e[0]:
                r["x-fuse-cache"] = r["x-fastapi-cache"] = "HIT"
                return k, gen, ns_gen, True, deepcopy(e[1])
            _CACHE.pop(k, None)
        r["x-fuse-cache"] = r["x-fastapi-cache"] = "MISS"
        return k, gen, ns_gen, False, None

    def _store(k: str, gen: int, ns_gen: int, val: Any) -> Any:
        with _LOCK:
            if gen == _GEN and ns_gen == _NS_GEN.get(ns, 0):
                _CACHE[k] = (time.monotonic() + expire if expire is not None else 9e18, deepcopy(val))
        return val

    def dec(fn: _F) -> _F:
        @wraps(fn)
        async def async_sw(*a: Any, **kw: Any) -> Any:
            k, gen, ns_gen, hit, cached = _lookup(fn, a, kw)
            return cached if hit else _store(k, gen, ns_gen, await fn(*a, **kw))

        @wraps(fn)
        def sw(*a: Any, **kw: Any) -> Any:
            k, gen, ns_gen, hit, cached = _lookup(fn, a, kw)
            return cached if hit else _store(k, gen, ns_gen, fn(*a, **kw))

        return cast("_F", _bind_cache_signature(fn, async_sw if iscoroutinefunction(fn) else sw))

    return dec
