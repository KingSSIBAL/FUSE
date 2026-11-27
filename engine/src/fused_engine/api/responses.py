"""Custom high-performance ORJSON response serializer for FUSE Engine."""

from __future__ import annotations

import dataclasses
import decimal
import uuid
from pathlib import Path
from typing import Any

import orjson
from fastapi.responses import JSONResponse

_JS_SAFE_MAX = (1 << 53) - 1


def custom_orjson_default(obj: Any) -> Any:  # noqa: C901  # ponytail: split when next touched
    if isinstance(obj, (uuid.UUID, Path)):
        return str(obj)
    if isinstance(obj, decimal.Decimal):
        return float(obj)
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if callable(md := getattr(obj, "model_dump", None)):
        return md(mode="json")
    for m in ("dict", "isoformat", "to_pydict", "as_py"):
        if callable(fn := getattr(obj, m, None)):
            return fn()
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _coerce_oversized_ints(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return str(val) if abs(val) > _JS_SAFE_MAX else val
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        return {f.name: _coerce_oversized_ints(getattr(val, f.name)) for f in dataclasses.fields(val)}
    if isinstance(val, dict):
        return {_coerce_oversized_ints(k): _coerce_oversized_ints(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set, frozenset)):
        res = [_coerce_oversized_ints(it) for it in val]
        return tuple(res) if isinstance(val, tuple) else res
    return val


class CustomORJSONResponse(JSONResponse):
    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        opts = orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_STRICT_INTEGER
        try:
            return orjson.dumps(content, default=custom_orjson_default, option=opts)
        except TypeError as exc:
            if "53-bit" not in str(exc) and "64-bit" not in str(exc):
                raise
            return orjson.dumps(_coerce_oversized_ints(content), default=lambda o: _coerce_oversized_ints(custom_orjson_default(o)), option=opts)
