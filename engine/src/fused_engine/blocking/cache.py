"""SQLite blocking_cache persistence, fingerprinting, and total-possible-pair arithmetic."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from fused_engine import sqlutil as su
from fused_engine.blocking.rules import _tables
from fused_engine.storage.models import Base, BlockingCache

logger = logging.getLogger(__name__)


def _parquet_token_for_target(store: Any, target: str) -> str:
    if store is None or getattr(store, "in_memory", True):
        return ""
    cdir = Path(rc) if (rc := getattr(store, "cache_dir", None)) else None
    sdir = Path(rs) if (rs := getattr(store, "sources_dir", None)) else None
    canon = su.canonical_source_name(target)
    cands = [cdir / f"{target}.parquet", cdir / f"norm_{canon}.parquet"] if target.startswith("norm_") and cdir else []
    if sdir:
        cands.extend((sdir / f"{canon}.parquet", sdir / f"{target}.parquet"))
    if cdir and not target.startswith("norm_"):
        cands.append(cdir / f"{target}.parquet")
    for pq_path in cands:
        if pq_path.is_file():
            with contextlib.suppress(OSError):
                st = pq_path.stat()
                return f"pq:{pq_path.name}:{st.st_mtime_ns}:{st.st_size}"
    return ""


def _memory_token_for_target(con: Any, target: str, tot: int) -> str:
    if con is None or not (0 < tot <= 100_000):
        return ""
    with contextlib.suppress(Exception):
        if cols := su.describe_cols(con, target):
            h_expr = f"hash({', '.join(su.escape_identifier(c) for c in cols)})"
            row = con.execute(
                f"SELECT COALESCE(SUM(CAST(({h_expr}) >> 12 AS UBIGINT)), 0), COALESCE(BIT_XOR(CAST({h_expr} AS UBIGINT)), 0) FROM {su.escape_identifier(target)}"  # noqa: S608
            ).fetchone()
            if row is not None:
                return f"mem:{row[0]}:{row[1]}"
    return ""


def blocking_cache_prefix(
    targets: Sequence[str],
    link_type: str,
    prop: float | None,
    seed: int,
    tot: int,
    *,
    con: Any = None,
    store: Any = None,
) -> str:
    eff_prop = prop if (prop is not None and prop < 1.0) else None
    base = f"{','.join(targets)}|{su.normalize_link_mode(link_type)}|{eff_prop}|{seed}|{tot}"
    tokens = [_parquet_token_for_target(store, t) or _memory_token_for_target(con, t, tot) for t in targets]
    if (
        store is not None
        and any(t.startswith("norm_") for t in targets)
        and callable(rc := getattr(store, "read_config", None))
    ):
        with contextlib.suppress(Exception):
            if macros := (rc() or {}).get("macros"):
                tokens.append(
                    f"mac:{hashlib.sha256(json.dumps(macros, sort_keys=True, default=str).encode()).hexdigest()[:12]}"
                )
    active_tokens = [tok for tok in tokens if tok]
    if not active_tokens:
        return base
    ver = hashlib.sha256("|".join(active_tokens).encode()).hexdigest()[:16]
    return f"{base}|v={ver}"


def blocking_rule_cache_key(
    prefix: str, rule_sql: str, arrays_to_explode: Sequence[str] | None = None
) -> tuple[str, str]:
    if arrays_to_explode is not None:
        arr = [str(c) for c in arrays_to_explode if c]
        fp = f"{prefix}|{rule_sql}|arr={','.join(arr)}"
    else:
        fp = f"{prefix}|{rule_sql}"
    return hashlib.sha256(fp.encode()).hexdigest(), fp


def _lookup_blocking_cache(store: Any, hashes: list[str]) -> dict[int, int]:
    if store is None or not hashes:
        return {}
    hit: dict[int, int] = {}
    with contextlib.suppress(Exception), store.uow() as u:
        for i, h in enumerate(hashes):
            if (cached := u.get(BlockingCache, h)) is not None and cached.est_pairs is not None:
                hit[i] = int(cached.est_pairs)
    return hit


def _merge_cache_batch(rows: Sequence[BlockingCache]) -> list[BlockingCache]:
    dedup: dict[str, BlockingCache] = {}
    for r in rows:
        if (prev := dedup.get(r.rule_hash)) is not None:
            dedup[r.rule_hash] = BlockingCache(
                rule_hash=r.rule_hash,
                input_fingerprint=r.input_fingerprint,
                est_pairs=r.est_pairs if r.est_pairs is not None else prev.est_pairs,
                largest_block_json=r.largest_block_json
                if r.largest_block_json is not None
                else prev.largest_block_json,
            )
        else:
            dedup[r.rule_hash] = r
    return list(dedup.values())


def _apply_blocking_cache_rows(u: Any, rows: Sequence[BlockingCache]) -> None:
    for row in rows:
        if (existing := u.get(BlockingCache, row.rule_hash)) is not None:
            existing.input_fingerprint = row.input_fingerprint
            if row.est_pairs is not None:
                existing.est_pairs = row.est_pairs
            if row.largest_block_json is not None:
                existing.largest_block_json = row.largest_block_json
        else:
            u.add(
                BlockingCache(
                    rule_hash=row.rule_hash,
                    input_fingerprint=row.input_fingerprint,
                    est_pairs=row.est_pairs,
                    largest_block_json=row.largest_block_json,
                )
            )
    u.flush()


def upsert_blocking_cache(store: Any, rows: Sequence[BlockingCache]) -> None:
    if not rows or store is None:
        return
    merged = _merge_cache_batch(rows)
    try:
        with store.uow() as u:
            _apply_blocking_cache_rows(u, merged)
    except IntegrityError:
        with contextlib.suppress(Exception), store.uow() as u2:
            u2.execute(text("DROP TABLE IF EXISTS blocking_cache"))
            Base.metadata.create_all(bind=u2.connection())
            _apply_blocking_cache_rows(u2, merged)
    except Exception:
        logger.debug("Skipping blocking_cache upsert due to storage error", exc_info=True)


_persist_blocking_cache = upsert_blocking_cache


def _resolve_cfg_map(cfg: Any, store: Any) -> Mapping[str, Any] | None:
    if cfg is None and store is not None and callable(getattr(store, "read_config", None)):
        with contextlib.suppress(Exception):
            cfg = store.read_config()
    return cfg if isinstance(cfg, Mapping) else None


def total_pairs_from_counts(cnts: Sequence[int], link_type: str = "dedupe_only") -> int:
    tot = sum(cnts)
    lt = su.normalize_link_mode(link_type)
    if lt in ("link", "link_only"):
        return max(0, (tot * tot - sum(c * c for c in cnts)) // 2) if len(cnts) >= 2 else 0
    return max(0, tot * (tot - 1) // 2)


def compute_total_possible_pairs(con: Any, input_tables: Any, link_type: str = "dedupe_only", store: Any = None) -> int:
    tbls = _tables(con, input_tables)
    lt = su.normalize_link_mode(link_type)
    targets = tbls if lt not in ("dedupe", "dedupe_only") and len(tbls) > 1 else [tbls[0]]
    return total_pairs_from_counts([su.count_table_rows(con, t, store) for t in targets], lt)


def _clamp_est(val: int, cap: int | None) -> int:
    return min(val, cap) if cap is not None else val
