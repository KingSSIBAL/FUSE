"""Pure medoid, Unary-FD MPD survivorship resolution, strategy selection, and conflict auditing."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.schemas.project_config import SurvivorshipConfig

if TYPE_CHECKING:
    from collections.abc import Sequence


def _canon_tie_key(val: Any) -> str:
    return "" if val is None else json.dumps(val, sort_keys=True, separators=(",", ":"), default=str)


def _freeze_hashable(val: Any) -> Any:
    if isinstance(val, list):
        return ("__list__", tuple(_freeze_hashable(x) for x in val))
    if isinstance(val, tuple):
        return ("__tuple__", tuple(_freeze_hashable(x) for x in val))
    if isinstance(val, Mapping):
        items = sorted(
            ((_canon_tie_key(k), _freeze_hashable(k), _freeze_hashable(v)) for k, v in val.items()), key=lambda t: t[0]
        )
        return ("__dict__", tuple((fk, fv) for _, fk, fv in items))
    if isinstance(val, (set, frozenset)):
        items_s = sorted(((_canon_tie_key(x), _freeze_hashable(x)) for x in val), key=lambda t: t[0])
        return ("__set__", tuple(fx for _, fx in items_s))
    return bytes(val) if isinstance(val, bytearray) else val


def _column_value_counts(
    records: Sequence[Mapping[str, Any]], columns: Sequence[str]
) -> tuple[dict[str, Counter[Any]], dict[str, dict[Any, Any]]]:
    counts: dict[str, Counter[Any]] = {c: Counter() for c in columns}
    orig_vals: dict[str, dict[Any, Any]] = {c: {} for c in columns}
    for rec in records:
        for c in columns:
            if (val := rec.get(c)) is not None:
                fk = _freeze_hashable(val)
                counts[c][fk] += 1
                orig_vals[c].setdefault(fk, val)
    return counts, orig_vals


def _select_medoid(
    records: Sequence[Mapping[str, Any]], columns: Sequence[str], counts: Mapping[str, Counter[Any]]
) -> dict[str, Any]:
    def _rank(rec: Mapping[str, Any]) -> tuple[int, int, tuple[int, ...], tuple[str, ...]]:
        agree = 0
        non_null = 0
        support: list[int] = []
        for c in columns:
            if (val := rec.get(c)) is not None:
                cnt = counts[c][_freeze_hashable(val)]
                agree += cnt - 1
                non_null += 1
                support.append(-cnt)
            else:
                support.append(0)
        return -agree, -non_null, tuple(support), tuple(_canon_tie_key(rec.get(c)) for c in columns)

    best = min(records, key=_rank)
    return {c: best.get(c) for c in columns}


def _pick_best_fd_tuple(
    medoid_tuple: tuple[Any, ...],
    medoid_frozen: tuple[Any, ...],
    columns: Sequence[str],
    counts: Mapping[str, Counter[Any]],
    valid_fd_tuples: Sequence[tuple[Any, ...]],
) -> dict[str, Any]:
    if not valid_fd_tuples:
        raise ValueError("valid_fd_tuples must not be empty when medoid requires repair.")

    def _rank_fd(cand: tuple[Any, ...]) -> tuple[int, tuple[str, ...]]:
        prod = 1
        agreements = 0
        for i, c in enumerate(columns):
            fk = _freeze_hashable(cand[i])
            prod *= counts[c].get(fk, 0) + 1
            if medoid_tuple[i] is not None and medoid_frozen[i] == fk:
                agreements += 1
        return -(prod << agreements), tuple(_canon_tie_key(v) for v in cand)

    best_tuple = min(valid_fd_tuples, key=_rank_fd)
    return dict(zip(columns, best_tuple, strict=True))


def _fill_medoid_nulls(
    medoid: dict[str, Any],
    columns: Sequence[str],
    counts: Mapping[str, Counter[Any]],
    orig_vals: Mapping[str, Mapping[Any, Any]],
) -> dict[str, Any]:
    for c in columns:
        if medoid[c] is None and counts[c]:
            best_fk = min(counts[c], key=lambda fk: (-counts[c][fk], _canon_tie_key(orig_vals[c][fk])))
            medoid[c] = orig_vals[c][best_fk]
    return medoid


def resolve_golden_record_fd_mpd(
    records: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    valid_fd_tuples: Sequence[tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """Resolve a cluster golden record via medoid anchoring and exact Unary-FD MPD survivorship."""
    if not records:
        raise ValueError("records must not be empty.")
    if not columns:
        return {}
    counts, orig_vals = _column_value_counts(records, columns)
    medoid = _select_medoid(records, columns, counts)
    if valid_fd_tuples is None:
        return _fill_medoid_nulls(medoid, columns, counts, orig_vals)
    n_cols = len(columns)
    for cand in valid_fd_tuples:
        if len(cand) != n_cols:
            raise ValueError(f"FD tuple length {len(cand)} does not match columns length {n_cols}.")
    medoid_tuple = tuple(medoid[c] for c in columns)
    medoid_frozen = tuple(_freeze_hashable(v) for v in medoid_tuple)
    if None not in medoid_tuple and medoid_frozen in {tuple(_freeze_hashable(v) for v in t) for t in valid_fd_tuples}:
        return medoid
    return _pick_best_fd_tuple(medoid_tuple, medoid_frozen, columns, counts, valid_fd_tuples)


class _FDGroupIndex:
    """Pre-indexed FD tuples for O(1) clean-medoid lookup and O(cluster_hits) repair."""

    __slots__ = ("by_col_val", "global_min", "n_cols", "tuples", "valid_frozen")

    def __init__(
        self, tuples: Sequence[tuple[Any, ...]], n_cols: int, global_min: tuple[Any, ...] | None = None
    ) -> None:
        self.n_cols = n_cols
        self.tuples = tuple(tuples)
        self.valid_frozen: set[tuple[Any, ...]] = set()
        self.by_col_val: tuple[dict[Any, list[int]], ...] = tuple({} for _ in range(n_cols))
        for idx, cand in enumerate(self.tuples):
            frozen = tuple(_freeze_hashable(v) for v in cand)
            self.valid_frozen.add(frozen)
            for col_i, fk in enumerate(frozen):
                self.by_col_val[col_i].setdefault(fk, []).append(idx)
        self.global_min = (
            global_min
            if global_min is not None
            else (min(self.tuples, key=lambda t: tuple(_canon_tie_key(v) for v in t)) if self.tuples else None)
        )


def _resolve_fd_group_indexed(
    records: Sequence[Mapping[str, Any]], columns: Sequence[str], fd_index: _FDGroupIndex
) -> dict[str, Any]:
    counts, _ = _column_value_counts(records, columns)
    medoid = _select_medoid(records, columns, counts)
    medoid_tuple = tuple(medoid[c] for c in columns)
    medoid_frozen = tuple(_freeze_hashable(v) for v in medoid_tuple)
    if None not in medoid_tuple and medoid_frozen in fd_index.valid_frozen:
        return medoid
    hit_indices: set[int] = set()
    for col_i, col in enumerate(columns):
        col_map = fd_index.by_col_val[col_i]
        for fk in counts[col]:
            if idxs := col_map.get(fk):
                hit_indices.update(idxs)
    if not hit_indices:
        if fd_index.global_min is None:
            raise ValueError("valid_fd_tuples must not be empty when medoid requires repair.")
        return dict(zip(columns, fd_index.global_min, strict=True))
    return _pick_best_fd_tuple(medoid_tuple, medoid_frozen, columns, counts, [fd_index.tuples[i] for i in hit_indices])


def parse_survivorship_config(cfg: Mapping[str, Any] | None) -> SurvivorshipConfig:
    raw = (cfg or {}).get("survivorship")
    if isinstance(raw, SurvivorshipConfig):
        return raw
    if isinstance(raw, Mapping):
        return SurvivorshipConfig.model_validate(dict(raw))
    return SurvivorshipConfig()


def _resolve_source_priority_value(
    records: Sequence[Mapping[str, Any]], col: str, priority: Sequence[str], fallback: Any
) -> Any:
    rank_map = {s.strip().lower(): i for i, s in enumerate(priority)}
    ranked = [
        (rank_map.get(str(r.get("source_dataset") or "").strip().lower(), len(rank_map)), r.get(col))
        for r in records
        if r.get(col) is not None
    ]
    return min(ranked, key=lambda t: (t[0], _canon_tie_key(t[1])))[1] if ranked else fallback


def _resolve_column_strategy_value(
    records: Sequence[Mapping[str, Any]], col: str, strategy: str, priority: Sequence[str], medoid_val: Any
) -> Any:
    if strategy in ("medoid", "fd_mpd"):
        return medoid_val
    if strategy == "source_priority":
        return _resolve_source_priority_value(records, col, priority, medoid_val)
    non_null = [r.get(col) for r in records if r.get(col) is not None]
    if not non_null:
        return None
    if strategy == "most_frequent":
        cnts, origs = _column_value_counts(records, (col,))
        best_fk = min(cnts[col], key=lambda fk: (-cnts[col][fk], _canon_tie_key(origs[col][fk])))
        return origs[col][best_fk]
    if strategy == "most_complete":
        return min(non_null, key=lambda v: (-len(str(v)), _canon_tie_key(v)))
    return non_null[-1]


def _collect_column_conflicts(
    records: Sequence[Mapping[str, Any]],
    attr_cols: Sequence[str],
    golden: Mapping[str, Any],
    surv_cfg: SurvivorshipConfig,
    fd_repaired_cols: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    for col in attr_cols:
        uniq: dict[Any, Any] = {}
        for rec in records:
            if (val := rec.get(col)) is not None:
                uniq.setdefault(_freeze_hashable(val), val)
        if len(uniq) > 1:
            strat = (
                "fd_mpd"
                if (col in fd_repaired_cols and col not in surv_cfg.column_strategies)
                else surv_cfg.column_strategies.get(col, surv_cfg.default_strategy)
            )
            cands = sorted(uniq.values(), key=_canon_tie_key)
            conflicts.append({"column": col, "strategy": strat, "chosen": golden.get(col), "candidates": cands})
    return conflicts


def _apply_fd_group_repairs(
    records: Sequence[Mapping[str, Any]],
    golden: dict[str, Any],
    valid_fd_by_group: Mapping[tuple[str, ...], Sequence[tuple[Any, ...]] | _FDGroupIndex] | None,
) -> frozenset[str]:
    repaired: set[str] = set()
    for g_cols, fds in (valid_fd_by_group or {}).items():
        if not all(c in golden for c in g_cols):
            continue
        if isinstance(fds, _FDGroupIndex):
            golden.update(_resolve_fd_group_indexed(records, g_cols, fds))
            repaired.update(g_cols)
        elif fds:
            golden.update(resolve_golden_record_fd_mpd(records, g_cols, valid_fd_tuples=fds))
            repaired.update(g_cols)
    return frozenset(repaired)


def resolve_cluster_golden_record(
    records: Sequence[Mapping[str, Any]],
    attr_cols: Sequence[str],
    surv_cfg: SurvivorshipConfig,
    valid_fd_by_group: Mapping[tuple[str, ...], Sequence[tuple[Any, ...]] | _FDGroupIndex] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not attr_cols:
        return {}, []
    golden = resolve_golden_record_fd_mpd(records, attr_cols, valid_fd_tuples=None)
    fd_repaired_cols = _apply_fd_group_repairs(records, golden, valid_fd_by_group)
    for col in attr_cols:
        if col in fd_repaired_cols and col not in surv_cfg.column_strategies:
            continue
        strat = surv_cfg.column_strategies.get(col, surv_cfg.default_strategy)
        if strat not in ("medoid", "fd_mpd"):
            golden[col] = _resolve_column_strategy_value(records, col, strat, surv_cfg.source_priority, golden[col])
    return golden, _collect_column_conflicts(records, attr_cols, golden, surv_cfg, fd_repaired_cols)


def _fd_canon_order_sql(g_cols: Sequence[str], alias: str = "") -> str:
    pfx = f"{alias}." if alias else ""
    return ", ".join(f"CAST(to_json({pfx}{su.escape_identifier(c)}) AS VARCHAR)" for c in g_cols)


@contextmanager
def _fd_temp_tables(cur: Any, tbl: str, fd_groups: Sequence[Sequence[str]], attr_set: frozenset[str]) -> Any:
    created: dict[tuple[str, ...], tuple[str, tuple[Any, ...]]] = {}
    q_tbl = su.escape_identifier(tbl)
    try:
        for grp in fd_groups:
            g_cols = tuple(c for c in grp if c in attr_set)
            if len(g_cols) < 2 or g_cols in created:
                continue
            q_cols = ", ".join(su.escape_identifier(c) for c in g_cols)
            not_null = " AND ".join(f"{su.escape_identifier(c)} IS NOT NULL" for c in g_cols)
            order_sql = _fd_canon_order_sql(g_cols)
            fd_tbl = f"_fuse_fd_{uuid.uuid4().hex[:8]}"
            q_fd = su.escape_identifier(fd_tbl)
            cur.execute(
                f"CREATE OR REPLACE TEMP TABLE {q_fd} AS "  # noqa: S608
                f"SELECT {q_cols} FROM ("
                f"SELECT {q_cols}, COUNT(*)::BIGINT AS __fd_cnt FROM {q_tbl} WHERE {not_null} GROUP BY {q_cols}"
                f") QUALIFY ROW_NUMBER() OVER (PARTITION BY {su.escape_identifier(g_cols[0])} ORDER BY __fd_cnt DESC, {order_sql}) = 1"
            )
            if (
                min_row := cur.execute(f"SELECT {q_cols} FROM {q_fd} ORDER BY {order_sql} LIMIT 1").fetchone()  # noqa: S608
            ) is not None:
                created[g_cols] = (fd_tbl, tuple(min_row))
            else:
                su.drop_rel(cur, fd_tbl)
        yield created
    finally:
        for fd_tbl, _ in created.values():
            with suppress(Exception):
                su.drop_rel(cur, fd_tbl)


def _load_batch_fd_indices(
    cur: Any, fd_tables: Mapping[tuple[str, ...], tuple[str, tuple[Any, ...]]], batch_tbl: str, batch_where: str
) -> dict[tuple[str, ...], _FDGroupIndex]:
    if not fd_tables:
        return {}
    indices: dict[tuple[str, ...], _FDGroupIndex] = {}
    q_batch = su.escape_identifier(batch_tbl)
    for g_cols, (fd_tbl, global_min) in fd_tables.items():
        q_fd = su.escape_identifier(fd_tbl)
        q_cols = ", ".join(su.escape_identifier(c) for c in g_cols)
        f_cols = ", ".join(f"f.{su.escape_identifier(c)}" for c in g_cols)
        f_order = _fd_canon_order_sql(g_cols, alias="f")
        qc0 = su.escape_identifier(g_cols[0])
        dep_qcs = [su.escape_identifier(c) for c in g_cols[1:]]
        val_ctes = [
            f"v{i} AS (SELECT DISTINCT {qc} FROM b WHERE {qc} IS NOT NULL)"  # noqa: S608
            for i, qc in enumerate(dep_qcs, start=1)
        ]
        joins = " ".join(f"LEFT JOIN v{i} s{i} ON f.{qc} = s{i}.{qc}" for i, qc in enumerate(dep_qcs, start=1))
        not_null = " OR ".join(f"s{i}.{qc} IS NOT NULL" for i, qc in enumerate(dep_qcs, start=1))
        part_by = ", ".join(f"s{i}.{qc}" for i, qc in enumerate(dep_qcs, start=1))
        ctes = [
            f"b AS (SELECT {q_cols} FROM {q_batch} WHERE {batch_where})",  # noqa: S608
            *val_ctes,
            f"q0 AS (SELECT {f_cols} FROM {q_fd} f SEMI JOIN (SELECT DISTINCT {qc0} FROM b WHERE {qc0} IS NOT NULL) s ON f.{qc0} = s.{qc0})",  # noqa: S608
            f"q_dep AS (SELECT {f_cols} FROM {q_fd} f {joins} WHERE {not_null} QUALIFY ROW_NUMBER() OVER (PARTITION BY {part_by} ORDER BY {f_order}) = 1)",  # noqa: S608
        ]
        sql = f"WITH {', '.join(ctes)} SELECT {q_cols} FROM q0 UNION SELECT {q_cols} FROM q_dep"  # noqa: S608
        rows = [tuple(r) for r in cur.execute(sql).fetchall()]
        indices[g_cols] = _FDGroupIndex(rows, len(g_cols), global_min=global_min)
    return indices
