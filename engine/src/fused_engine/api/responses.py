"""Custom high-performance JSON response serializer backed by pydantic_core for FUSE Engine."""

from __future__ import annotations

import dataclasses
import datetime
import decimal
import uuid
from pathlib import Path
from typing import Any

import pydantic_core
from fastapi.responses import JSONResponse
from pydantic import BaseModel

_JS_SAFE_MAX = (1 << 53) - 1
_SAFE_LEAF_TYPES = (str, float, bool, type(None), uuid.UUID, Path, datetime.date, datetime.time)
_PRIMITIVE_ENCODERS: tuple[tuple[type | tuple[type, ...], Any], ...] = (
    ((uuid.UUID, Path), str),
    (decimal.Decimal, lambda d: None if d.is_nan() else float(d)),
    ((set, frozenset), list),
    (bytes, lambda b: b.decode("utf-8", errors="replace")),
)


def custom_orjson_default(obj: Any) -> Any:
    for types, encoder in _PRIMITIVE_ENCODERS:
        if isinstance(obj, types):
            return encoder(obj)
    if callable(md := getattr(obj, "model_dump", None)):
        return md(mode="json")
    for m in ("isoformat", "to_pydict", "as_py"):
        if callable(fn := getattr(obj, m, None)):
            return fn()
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _needs_prepare(val: Any) -> bool:
    if isinstance(val, _SAFE_LEAF_TYPES):
        return False
    if isinstance(val, int):
        return abs(val) > _JS_SAFE_MAX
    if isinstance(val, dict):
        return any(_needs_prepare(k) or _needs_prepare(v) for k, v in val.items())
    if isinstance(val, (list, tuple)):
        return any(_needs_prepare(it) for it in val)
    return True


def _prepare_scalar(val: Any) -> Any:
    if isinstance(val, _SAFE_LEAF_TYPES):
        return val
    if isinstance(val, int):
        return str(val) if abs(val) > _JS_SAFE_MAX else val
    if isinstance(val, decimal.Decimal):
        return None if val.is_nan() else float(val)
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, BaseModel):
        return _prepare_json(val.model_dump(mode="json"))
    return val


def _prepare_json(val: Any) -> Any:
    if isinstance(val, dict):
        return {_prepare_json(k): _prepare_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set, frozenset)):
        return [_prepare_json(it) for it in val]
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        return {f.name: _prepare_json(getattr(val, f.name)) for f in dataclasses.fields(val)}
    return _prepare_scalar(val)


class CustomORJSONResponse(JSONResponse):
    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        payload = _prepare_json(content) if _needs_prepare(content) else content
        try:
            return pydantic_core.to_json(
                payload, inf_nan_mode="null", fallback=lambda o: _prepare_json(custom_orjson_default(o))
            )
        except pydantic_core.PydanticSerializationError as exc:
            msg = str(exc)
            if "not JSON serializable" in msg or "Unable to serialize" in msg:
                raise TypeError(msg) from exc
            raise
