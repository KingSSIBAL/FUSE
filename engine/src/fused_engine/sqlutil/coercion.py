"""Numeric coercion, streaming row iteration, Arrow paging, and deterministic seed/provenance helpers."""

from __future__ import annotations

import hashlib
import json
import math
import random
from contextlib import suppress
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator


def finite_float(val: object, name: str = "value") -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite real number")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite")
    return f


def non_bool_int(val: object, name: str = "value") -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer")
    return val


def clamp_prob(val: float, eps: float = 1e-6) -> float:
    pf = finite_float(val, "probability")
    ef = finite_float(eps, "eps")
    if not (0.0 < ef < 0.5):
        raise ValueError("eps must be strictly inside (0, 0.5)")
    return min(1.0 - ef, max(ef, pf))


def sigmoid(z: float, *, clamp: float = 500.0) -> float:
    zf = finite_float(z, "z")
    lim = finite_float(clamp, "clamp")
    if zf >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(zf, lim)))
    ez = math.exp(max(zf, -lim))
    return ez / (1.0 + ez)


def iter_rows(con: Any, sql: str, *, chunk_size: int = 10_000, params: Any = None) -> Iterator[tuple[Any, ...]]:
    cur = con.execute(sql, params) if params is not None else con.execute(sql)
    while batch := cur.fetchmany(chunk_size):
        yield from batch


def _fmt_interval(v: Any) -> str | None:
    if v is None:
        return None
    m, d, ns = (
        (v, 0, 0)
        if isinstance(v, int)
        else ((0, int(v[0]), int(v[1]) * 1_000_000) if len(v) == 2 else (int(v[0]), int(v[1]), int(v[2])))
    )
    y, mo, ms = abs(m) // 12, abs(m) % 12, "-" if m < 0 else ""
    pts = [
        *(f"{ms}{x} {u}{'s' * (x != 1)}" for x, u in ((y, "year"), (mo, "month")) if x),
        *([f"{d} day{'s' * (abs(d) != 1)}"] if d else []),
    ]
    if ns or not pts:
        hr, rem = divmod(abs(ns), 3_600_000_000_000)
        mn, rem = divmod(rem, 60_000_000_000)
        sc, sub = divmod(rem, 1_000_000_000)
        pts.append(f"{'-' * (ns < 0)}{hr:02d}:{mn:02d}:{sc:02d}{f'.{sub:09d}'.rstrip('0') if sub else ''}")
    return " ".join(pts)


def fetch_arrow_page(cur: Any, query: str, params: Any = None) -> tuple[list[str], Any]:
    raw_q: object = query
    if not isinstance(raw_q, str) or not raw_q.strip():
        raise ValueError("Query cannot be empty")
    res = cur.execute(query, params) if params is not None else cur.execute(query)
    fns = (getattr(res, a, None) for a in ("to_arrow_table", "fetch_arrow_table"))
    if fn := next((f for f in fns if callable(f)), None):
        pa, tbl = __import__("pyarrow"), fn()
        for i, fld in enumerate(tbl.schema):
            if pa.types.is_decimal(fld.type):
                if fld.type.scale == 0:
                    try:
                        col = tbl.column(i).cast(pa.int64())
                    except Exception:
                        col = tbl.column(i).cast(pa.string())
                    tbl = tbl.set_column(i, fld.name, col)
                else:
                    with suppress(Exception):
                        tbl = tbl.set_column(i, fld.name, tbl.column(i).cast(pa.float64()))
            elif pa.types.is_interval(fld.type):
                tbl = tbl.set_column(
                    i, fld.name, pa.array(list(map(_fmt_interval, tbl.column(i).to_pylist())), type=pa.string())
                )
        return list(tbl.column_names), list(tbl.to_pylist())
    cols = [str(d[0]) for d in (cur.description or ())]
    return cols, [dict(zip(cols, r, strict=False)) for r in res.fetchall()]


def resolve_project_seed(cfg: Any = None, override_seed: Any = None, **kw: Any) -> int:
    raw = override_seed if override_seed is not None else (cfg or {}).get("seed", 42)
    out = [42, 0]
    for i, val in enumerate((raw, kw.get("step_offset", 0))):
        if val is not None and not isinstance(val, bool):
            with suppress(TypeError, ValueError, OverflowError):
                out[i] = abs(int(val))
    return min(2_147_483_647, out[0] + out[1])


def apply_deterministic_seed(con: Any, seed: int = 42) -> int:
    # shortcut: setseed() only seeds single-threaded DuckDB random(), use REPEATABLE (seed) or hash(col, seed) for parallel scans.
    eff = resolve_project_seed(override_seed=seed)
    random.seed(eff)
    with suppress(Exception):
        con.execute("SELECT setseed(?)", [(eff & 0x7FFFFFFF) / float(0x7FFFFFFF)])
    return eff


def derive_table_sample_seed(seed: int, index: int) -> int:
    """Derive an independent deterministic 31-bit DuckDB sampling seed for each source table index."""
    base = int(seed)
    if index <= 0:
        return base
    digest = hashlib.blake2b(f"{base}:{index}".encode(), digest_size=4).digest()
    derived = int.from_bytes(digest, "little") & 0x7FFFFFFF
    return derived if derived != base else ((derived + 1) & 0x7FFFFFFF)


def build_uk_rap_provenance(cfg: Any = None, *, seed: int | None = None) -> dict[str, Any]:
    import importlib.metadata

    import duckdb

    c = cfg or {}
    eff = resolve_project_seed(cfg, override_seed=seed)
    can = {k: v for k, v in c.items() if k not in ("active_model_version", "calibration")}
    h16 = hashlib.sha256(json.dumps(can | {"seed": eff}, sort_keys=True, default=str).encode())
    sv = importlib.metadata.version("splink")
    d = {"standard": "GUILD / UK-RAP-AQUA", "seed": eff, "duckdb_version": str(duckdb.__version__)}
    return d | {"settings_hash16": h16.hexdigest()[:16], "splink_version": sv}
