"""Medoid-anchored Unary-FD heuristic survivorship resolution, strategy selection, and conflict auditing."""

from __future__ import annotations

import json
import math
import uuid
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.schemas.project_config import SurvivorshipConfig

if TYPE_CHECKING:
    from collections.abc import Sequence


def _json_safe(val: Any) -> Any:
    if isinstance(val, float) and not math.isfinite(val):
        return "NaN" if math.isnan(val) else ("Infinity" if val > 0.0 else "-Infinity")
    if isinstance(val, (list, tuple)):
        return [_json_safe(x) for x in val]
    if isinstance(val, Mapping):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (set, frozenset)):
        return sorted((_json_safe(x) for x in val), key=lambda x: json.dumps(x, sort_keys=True, default=str))
    return val


def _canon_tie_key(val: Any) -> str:
    return (
        ""
        if val is None
        else json.dumps(_json_safe(val), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)
    )


def _freeze_hashable(val: Any) -> Any:
    if isinstance(val, float) and math.isnan(val):
        return ("__float_nan__",)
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


def _rank_fd_candidate(
    cand: tuple[Any, ...],
    medoid_tuple: tuple[Any, ...],
    medoid_frozen: tuple[Any, ...],
    columns: Sequence[str],
    counts: Mapping[str, Counter[Any]],
    tuple_freqs: Mapping[tuple[Any, ...], int] | None = None,
    pinned_frozen: Mapping[int, Any] | None = None,
) -> tuple[int, int, int, tuple[str, ...]]:
    """Medoid-anchored Laplace-smoothed log-support heuristic score: -(prod << agreements).

    Maximizes sum_i log(count_i(v_i) + 1) + (ln 2) * sum_i 1[m_i is not None and v_i == m_i]
    via exact integer arithmetic, prioritizing pinned column_strategies overrides first,
    then breaking ties by global corpus tuple frequency and canonical serialized key.
    """
    prod = 1
    agreements = 0
    pin_hits = 0
    frozen_cand: list[Any] = []
    for i, c in enumerate(columns):
        fk = _freeze_hashable(cand[i])
        frozen_cand.append(fk)
        prod *= counts[c].get(fk, 0) + 1
        if medoid_tuple[i] is not None and medoid_frozen[i] == fk:
            agreements += 1
        if pinned_frozen is not None and i in pinned_frozen and pinned_frozen[i] == fk:
            pin_hits += 1
    freq = tuple_freqs.get(tuple(frozen_cand), 0) if tuple_freqs else 0
    return -pin_hits, -(prod << agreements), -freq, tuple(_canon_tie_key(v) for v in cand)


def _pick_best_fd_tuple(
    medoid_tuple: tuple[Any, ...],
    medoid_frozen: tuple[Any, ...],
    columns: Sequence[str],
    counts: Mapping[str, Counter[Any]],
    valid_fd_tuples: Sequence[tuple[Any, ...]],
    *,
    tuple_freqs: Mapping[tuple[Any, ...], int] | None = None,
    pinned_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not valid_fd_tuples:
        raise ValueError("valid_fd_tuples must not be empty when medoid requires repair.")
    pinned_frozen = (
        {i: _freeze_hashable(pinned_overrides[c]) for i, c in enumerate(columns) if c in pinned_overrides}
        if pinned_overrides
        else None
    )
    best_tuple = min(
        valid_fd_tuples,
        key=lambda cand: _rank_fd_candidate(
            cand, medoid_tuple, medoid_frozen, columns, counts, tuple_freqs, pinned_frozen
        ),
    )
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
    """Resolve a cluster golden record via medoid anchoring and a Laplace-smoothed log-support Unary-FD heuristic.

    Returns the cluster medoid directly when all columns are non-null and FD-valid; otherwise picks the
    valid FD tuple maximizing sum_i log(count_i(v_i) + 1) + (ln 2) * medoid_agreements (exact integer
    heuristic `-(prod << agreements)`), breaking ties by corpus frequency and canonical tie-key.
    Retained under the `fd_mpd` strategy identifier for API compatibility.
    """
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

    __slots__ = ("by_col_val", "global_min", "n_cols", "tuple_freqs", "tuples", "valid_frozen")

    def __init__(
        self,
        tuples: Sequence[tuple[Any, ...]],
        n_cols: int,
        global_min: tuple[Any, ...] | None = None,
        tuple_freqs: Mapping[tuple[Any, ...], int] | None = None,
    ) -> None:
        self.n_cols = n_cols
        self.tuples = tuple(tuples)
        self.valid_frozen: set[tuple[Any, ...]] = set()
        self.by_col_val: tuple[dict[Any, list[int]], ...] = tuple({} for _ in range(n_cols))
        self.tuple_freqs: dict[tuple[Any, ...], int] = dict(tuple_freqs or {})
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


def _hit_candidates_for_group(
    counts: Mapping[str, Counter[Any]],
    columns: Sequence[str],
    fd_index: _FDGroupIndex,
    pinned_overrides: Mapping[str, Any] | None = None,
) -> list[tuple[Any, ...]]:
    hit_indices: set[int] = set()
    for col_i, col in enumerate(columns):
        col_map = fd_index.by_col_val[col_i]
        for fk in counts[col]:
            if idxs := col_map.get(fk):
                hit_indices.update(idxs)
        if (
            pinned_overrides
            and col in pinned_overrides
            and (idxs := col_map.get(_freeze_hashable(pinned_overrides[col])))
        ):
            hit_indices.update(idxs)
    if hit_indices:
        return [fd_index.tuples[i] for i in hit_indices]
    if fd_index.global_min is not None:
        return [fd_index.global_min]
    return []


def _resolve_fd_group_indexed(
    records: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    fd_index: _FDGroupIndex,
    pinned_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    counts, _ = _column_value_counts(records, columns)
    medoid = _select_medoid(records, columns, counts)
    medoid_tuple = tuple(medoid[c] for c in columns)
    medoid_frozen = tuple(_freeze_hashable(v) for v in medoid_tuple)
    has_pin = bool(pinned_overrides and any(c in pinned_overrides for c in columns))
    if not has_pin and None not in medoid_tuple and medoid_frozen in fd_index.valid_frozen:
        return medoid
    cands = _hit_candidates_for_group(counts, columns, fd_index, pinned_overrides)
    if not cands:
        raise ValueError("valid_fd_tuples must not be empty when medoid requires repair.")
    return _pick_best_fd_tuple(
        medoid_tuple,
        medoid_frozen,
        columns,
        counts,
        cands,
        tuple_freqs=fd_index.tuple_freqs,
        pinned_overrides=pinned_overrides,
    )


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
            cands = [_json_safe(v) for v in sorted(uniq.values(), key=_canon_tie_key)]
            conflicts.append(
                {"column": col, "strategy": strat, "chosen": _json_safe(golden.get(col)), "candidates": cands}
            )
    return conflicts


def _group_overlapping_fds(
    active: Sequence[tuple[tuple[str, ...], Sequence[tuple[Any, ...]] | _FDGroupIndex]],
) -> list[list[tuple[tuple[str, ...], Sequence[tuple[Any, ...]] | _FDGroupIndex]]]:
    visited = [False] * len(active)
    comps: list[list[tuple[tuple[str, ...], Sequence[tuple[Any, ...]] | _FDGroupIndex]]] = []
    col_sets = [set(g_cols) for g_cols, _ in active]
    for i in range(len(active)):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[tuple[tuple[str, ...], Sequence[tuple[Any, ...]] | _FDGroupIndex]] = []
        while stack:
            cur_i = stack.pop()
            comp.append(active[cur_i])
            for j in range(len(active)):
                if not visited[j] and (col_sets[cur_i] & col_sets[j]):
                    visited[j] = True
                    stack.append(j)
        comps.append(comp)
    return comps


_JoinStep = tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[tuple[int, str], ...],
    dict[tuple[Any, ...], list[tuple[tuple[Any, ...], tuple[Any, ...], int]]],
]


def _seed_component_hits(
    indices: Sequence[tuple[tuple[str, ...], _FDGroupIndex]],
    counts: Mapping[str, Counter[Any]],
    pinned_overrides: Mapping[str, Any],
) -> list[set[int]]:
    hits: list[set[int]] = []
    for g_cols, fd_idx in indices:
        h: set[int] = set()
        for col_i, col in enumerate(g_cols):
            col_map = fd_idx.by_col_val[col_i]
            for fk in counts[col]:
                if idxs := col_map.get(fk):
                    h.update(idxs)
            if col in pinned_overrides and (idxs := col_map.get(_freeze_hashable(pinned_overrides[col]))):
                h.update(idxs)
        hits.append(h)
    return hits


def _collect_shared_hit_vals(
    indices: Sequence[tuple[tuple[str, ...], _FDGroupIndex]], hits: Sequence[set[int]], shared: set[str]
) -> dict[str, set[Any]]:
    vals_by_col: dict[str, set[Any]] = {c: set() for c in shared}
    for (g_cols, fd_idx), h in zip(indices, hits, strict=True):
        shared_pos = [(i, c) for i, c in enumerate(g_cols) if c in shared]
        for idx in h:
            tup = fd_idx.tuples[idx]
            for pos, col in shared_pos:
                vals_by_col[col].add(_freeze_hashable(tup[pos]))
    return vals_by_col


def _apply_shared_hit_vals(
    indices: Sequence[tuple[tuple[str, ...], _FDGroupIndex]], hits: list[set[int]], vals_by_col: Mapping[str, set[Any]]
) -> bool:
    grew = False
    for (g_cols, fd_idx), h in zip(indices, hits, strict=True):
        before = len(h)
        for col_i, col in enumerate(g_cols):
            if vals := vals_by_col.get(col):
                col_map = fd_idx.by_col_val[col_i]
                for fk in vals:
                    if idxs := col_map.get(fk):
                        h.update(idxs)
        grew = grew or len(h) > before
    return grew


def _propagate_component_hits(indices: Sequence[tuple[tuple[str, ...], _FDGroupIndex]], hits: list[set[int]]) -> None:
    shared = {c for c, cnt in Counter(c for g_cols, _ in indices for c in g_cols).items() if cnt > 1}
    if not shared:
        return
    for _ in range(len(indices)):
        vals_by_col = _collect_shared_hit_vals(indices, hits, shared)
        if not _apply_shared_hit_vals(indices, hits, vals_by_col):
            break


def _order_component_groups(
    indices: Sequence[tuple[tuple[str, ...], _FDGroupIndex]], hits: Sequence[set[int]]
) -> list[int]:
    n = len(indices)
    start = min(range(n), key=lambda i: (len(hits[i]) == 0, len(hits[i]), i))
    order = [start]
    covered = set(indices[start][0])
    remaining = [i for i in range(n) if i != start]
    while remaining:
        nxt = next((i for i in remaining if set(indices[i][0]) & covered), remaining[0])
        order.append(nxt)
        covered.update(indices[nxt][0])
        remaining.remove(nxt)
    return order


def _build_indexed_join_plan(
    indices: Sequence[tuple[tuple[str, ...], _FDGroupIndex]],
    hits: Sequence[set[int]],
    counts: Mapping[str, Counter[Any]],
    medoid: Mapping[str, Any],
    pinned_overrides: Mapping[str, Any],
) -> list[_JoinStep]:
    plan: list[_JoinStep] = []
    covered: set[str] = set()
    for gi in _order_component_groups(indices, hits):
        g_cols, fd_idx = indices[gi]
        med_t = tuple(medoid[c] for c in g_cols)
        med_f = tuple(_freeze_hashable(v) for v in med_t)
        pin_f = {i: _freeze_hashable(pinned_overrides[c]) for i, c in enumerate(g_cols) if c in pinned_overrides}
        cands = [fd_idx.tuples[i] for i in hits[gi]]
        cands.sort(key=lambda t: _rank_fd_candidate(t, med_t, med_f, g_cols, counts, fd_idx.tuple_freqs, pin_f or None))
        shared_cols = tuple(c for c in g_cols if c in covered)
        shared_pos = tuple(g_cols.index(c) for c in shared_cols)
        new_cols = tuple((i, c) for i, c in enumerate(g_cols) if c not in covered)
        by_key: dict[tuple[Any, ...], list[tuple[tuple[Any, ...], tuple[Any, ...], int]]] = {}
        for tup in cands:
            ftup = tuple(_freeze_hashable(v) for v in tup)
            key = tuple(ftup[p] for p in shared_pos)
            by_key.setdefault(key, []).append((tup, ftup, fd_idx.tuple_freqs.get(ftup, 0)))
        plan.append((g_cols, shared_cols, new_cols, by_key))
        covered.update(g_cols)
    return plan


def _join_fd_assignments(
    idx: int,
    assigned: dict[str, tuple[Any, Any]],
    freq_sum: int,
    plan: Sequence[_JoinStep],
    out: list[tuple[dict[str, Any], int]],
    max_solutions: int = 4096,
) -> None:
    if len(out) >= max_solutions:
        return
    if idx == len(plan):
        out.append(({c: orig for c, (orig, _) in assigned.items()}, freq_sum))
        return
    _, shared_cols, new_cols, by_key = plan[idx]
    key = tuple(assigned[c][1] for c in shared_cols)
    for tup, ftup, freq in by_key.get(key, ()):
        for pos, col in new_cols:
            assigned[col] = (tup[pos], ftup[pos])
        _join_fd_assignments(idx + 1, assigned, freq_sum + freq, plan, out, max_solutions)
        for _, col in new_cols:
            del assigned[col]
        if len(out) >= max_solutions:
            return


def _run_component_join(
    indices: Sequence[tuple[tuple[str, ...], _FDGroupIndex]],
    hits: list[set[int]],
    counts: Mapping[str, Counter[Any]],
    medoid: Mapping[str, Any],
    pinned_overrides: Mapping[str, Any],
) -> list[tuple[dict[str, Any], int]]:
    _propagate_component_hits(indices, hits)
    if any(not h for h in hits):
        return []
    plan = _build_indexed_join_plan(indices, hits, counts, medoid, pinned_overrides)
    joint: list[tuple[dict[str, Any], int]] = []
    _join_fd_assignments(0, {}, 0, plan, joint)
    return joint


def _resolve_overlapping_fd_component(
    records: Sequence[Mapping[str, Any]],
    comp: Sequence[tuple[tuple[str, ...], Sequence[tuple[Any, ...]] | _FDGroupIndex]],
    pinned_overrides: Mapping[str, Any],
) -> dict[str, Any]:
    union_cols = tuple(dict.fromkeys(c for g_cols, _ in comp for c in g_cols))
    counts, _ = _column_value_counts(records, union_cols)
    medoid = _select_medoid(records, union_cols, counts)
    medoid_tuple = tuple(medoid[c] for c in union_cols)
    medoid_frozen = tuple(_freeze_hashable(v) for v in medoid_tuple)
    indices = [
        (g_cols, fds if isinstance(fds, _FDGroupIndex) else _FDGroupIndex(fds, len(g_cols))) for g_cols, fds in comp
    ]
    hits = _seed_component_hits(indices, counts, pinned_overrides)
    joint = _run_component_join(indices, hits, counts, medoid, pinned_overrides) if any(hits) else []
    if not joint and indices[0][1].tuples:
        gmin = indices[0][1].global_min
        seed_idx = indices[0][1].tuples.index(gmin) if gmin in indices[0][1].tuples else 0
        fallback_hits: list[set[int]] = [{seed_idx}, *(set() for _ in range(len(indices) - 1))]
        joint = _run_component_join(indices, fallback_hits, counts, medoid, pinned_overrides)
    if joint:
        cands_u = [tuple(sol[c] for c in union_cols) for sol, _ in joint]
        freqs_u = {tuple(_freeze_hashable(sol[c]) for c in union_cols): fsum for sol, fsum in joint}
        return _pick_best_fd_tuple(
            medoid_tuple,
            medoid_frozen,
            union_cols,
            counts,
            cands_u,
            tuple_freqs=freqs_u,
            pinned_overrides=pinned_overrides,
        )
    # Contradictory FD tables (empty intersection): resolve sequentially without overwriting earlier locked columns
    locked: dict[str, Any] = {}
    for g_cols, fds in comp:
        sub_pins = {**pinned_overrides, **locked}
        res = (
            _resolve_fd_group_indexed(records, g_cols, fds, sub_pins)
            if isinstance(fds, _FDGroupIndex)
            else _pick_best_fd_tuple(
                tuple(medoid[c] for c in g_cols),
                tuple(_freeze_hashable(medoid[c]) for c in g_cols),
                g_cols,
                counts,
                fds,
                pinned_overrides=sub_pins,
            )
        )
        for c, v in res.items():
            locked.setdefault(c, v)
    return locked


def _resolve_single_fd_group(
    records: Sequence[Mapping[str, Any]],
    g_cols: tuple[str, ...],
    fds: Sequence[tuple[Any, ...]] | _FDGroupIndex,
    pinned_overrides: Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(fds, _FDGroupIndex):
        return _resolve_fd_group_indexed(records, g_cols, fds, pinned_overrides)
    counts, _ = _column_value_counts(records, g_cols)
    medoid = _select_medoid(records, g_cols, counts)
    medoid_tuple = tuple(medoid[c] for c in g_cols)
    medoid_frozen = tuple(_freeze_hashable(v) for v in medoid_tuple)
    has_pin = any(c in pinned_overrides for c in g_cols)
    if (
        not has_pin
        and None not in medoid_tuple
        and medoid_frozen in {tuple(_freeze_hashable(v) for v in t) for t in fds}
    ):
        return medoid
    return _pick_best_fd_tuple(medoid_tuple, medoid_frozen, g_cols, counts, fds, pinned_overrides=pinned_overrides)


def _apply_fd_group_repairs(
    records: Sequence[Mapping[str, Any]],
    golden: dict[str, Any],
    valid_fd_by_group: Mapping[tuple[str, ...], Sequence[tuple[Any, ...]] | _FDGroupIndex] | None,
    pinned_overrides: Mapping[str, Any] | None = None,
) -> frozenset[str]:
    active: list[tuple[tuple[str, ...], Sequence[tuple[Any, ...]] | _FDGroupIndex]] = [
        (g_cols, fds)
        for g_cols, fds in (valid_fd_by_group or {}).items()
        if all(c in golden for c in g_cols) and (isinstance(fds, _FDGroupIndex) or bool(fds))
    ]
    pins = pinned_overrides or {}
    repaired: set[str] = set()
    for comp in _group_overlapping_fds(active):
        if len(comp) == 1:
            g_cols, fds = comp[0]
            golden.update(_resolve_single_fd_group(records, g_cols, fds, pins))
            repaired.update(g_cols)
        else:
            golden.update(_resolve_overlapping_fd_component(records, comp, pins))
            for g_cols, _ in comp:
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
    # Resolve explicit column_strategies BEFORE FD repair so FD selection honors them without breaking FDs
    pinned_overrides: dict[str, Any] = {}
    for col, strat in surv_cfg.column_strategies.items():
        if col in golden and strat not in ("medoid", "fd_mpd"):
            pinned_overrides[col] = _resolve_column_strategy_value(
                records, col, strat, surv_cfg.source_priority, golden[col]
            )
    fd_repaired_cols = _apply_fd_group_repairs(records, golden, valid_fd_by_group, pinned_overrides)
    for col in attr_cols:
        if col in fd_repaired_cols:
            continue
        if col in pinned_overrides:
            golden[col] = pinned_overrides[col]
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
            if not grp or grp[0] not in attr_set:
                continue
            g_cols = tuple(dict.fromkeys(c for c in grp if c in attr_set))
            if len(g_cols) < 2 or g_cols in created:
                continue
            q_cols = ", ".join(su.escape_identifier(c) for c in g_cols)
            not_null = " AND ".join(f"{su.escape_identifier(c)} IS NOT NULL" for c in g_cols)
            order_sql = _fd_canon_order_sql(g_cols)
            fd_tbl = f"_fuse_fd_{uuid.uuid4().hex[:8]}"
            q_fd = su.escape_identifier(fd_tbl)
            cur.execute(
                f"CREATE OR REPLACE TEMP TABLE {q_fd} AS "  # noqa: S608
                f"SELECT {q_cols}, __fd_cnt FROM ("
                f"SELECT {q_cols}, COUNT(*)::BIGINT AS __fd_cnt FROM {q_tbl} WHERE {not_null} GROUP BY {q_cols}"
                f") QUALIFY ROW_NUMBER() OVER (PARTITION BY {su.escape_identifier(g_cols[0])} ORDER BY __fd_cnt DESC, {order_sql}) = 1"
            )
            if (
                min_row := cur.execute(
                    f"SELECT {q_cols} FROM {q_fd} ORDER BY __fd_cnt DESC, {order_sql} LIMIT 1"  # noqa: S608
                ).fetchone()
            ) is not None:
                created[g_cols] = (fd_tbl, tuple(min_row))
            else:
                su.drop_rel(cur, fd_tbl)
        yield created
    finally:
        for fd_tbl, _ in created.values():
            with suppress(Exception):
                su.drop_rel(cur, fd_tbl)


def _fetch_fd_group_batch_rows(
    cur: Any,
    g_cols: tuple[str, ...],
    fd_tbl: str,
    batch_tbl: str,
    batch_where: str,
    extra_col_vals: Mapping[str, Mapping[Any, Any]] | None = None,
) -> list[tuple[tuple[Any, ...], int]]:
    q_batch, q_fd = su.escape_identifier(batch_tbl), su.escape_identifier(fd_tbl)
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
        f"q0 AS (SELECT {f_cols}, f.__fd_cnt FROM {q_fd} f SEMI JOIN (SELECT DISTINCT {qc0} FROM b WHERE {qc0} IS NOT NULL) s ON f.{qc0} = s.{qc0})",  # noqa: S608
        f"q_dep AS (SELECT {f_cols}, f.__fd_cnt FROM {q_fd} f {joins} WHERE {not_null} QUALIFY ROW_NUMBER() OVER (PARTITION BY {part_by} ORDER BY f.__fd_cnt DESC, {f_order}) = 1)",  # noqa: S608
    ]
    unions = [
        f"SELECT {q_cols}, __fd_cnt FROM q0",  # noqa: S608
        f"SELECT {q_cols}, __fd_cnt FROM q_dep",  # noqa: S608
    ]
    params: list[Any] = []
    if extra_col_vals:
        for col_idx, col in enumerate(g_cols):
            if vals := sorted((extra_col_vals.get(col) or {}).values(), key=_canon_tie_key):
                qc = su.escape_identifier(col)
                ph = ", ".join("?" for _ in vals)
                if col_idx == 0:
                    unions.append(f"SELECT {f_cols}, f.__fd_cnt FROM {q_fd} f WHERE f.{qc} IN ({ph})")  # noqa: S608
                else:
                    unions.append(
                        f"SELECT {f_cols}, f.__fd_cnt FROM {q_fd} f WHERE f.{qc} IN ({ph}) "  # noqa: S608
                        f"QUALIFY ROW_NUMBER() OVER (PARTITION BY f.{qc} ORDER BY f.__fd_cnt DESC, {f_order}) = 1"
                    )
                params.extend(vals)
    sql = f"WITH {', '.join(ctes)} {' UNION '.join(unions)}"
    raw = cur.execute(sql, params).fetchall()
    n = len(g_cols)
    return [(tuple(r[:n]), int(r[n])) for r in raw]


def _merge_fd_batch_rows(
    g_cols: tuple[str, ...],
    rows: Sequence[tuple[tuple[Any, ...], int]],
    g_map: dict[tuple[Any, ...], tuple[tuple[Any, ...], int]],
    shared_cols: set[str],
    discovered: dict[str, dict[Any, Any]],
) -> bool:
    grew = False
    for tup, freq in rows:
        fk = tuple(_freeze_hashable(v) for v in tup)
        if fk not in g_map:
            g_map[fk] = (tup, freq)
            grew = True
        elif freq > g_map[fk][1]:
            g_map[fk] = (tup, freq)
        for col, val, fval in zip(g_cols, tup, fk, strict=True):
            if col in shared_cols and val is not None:
                discovered[col].setdefault(fval, val)
    return grew


def _load_batch_fd_indices(
    cur: Any, fd_tables: Mapping[tuple[str, ...], tuple[str, tuple[Any, ...]]], batch_tbl: str, batch_where: str
) -> dict[tuple[str, ...], _FDGroupIndex]:
    if not fd_tables:
        return {}
    shared_cols = {c for c, cnt in Counter(c for g_cols in fd_tables for c in g_cols).items() if cnt > 1}
    loaded: dict[tuple[str, ...], dict[tuple[Any, ...], tuple[tuple[Any, ...], int]]] = {
        g_cols: {} for g_cols in fd_tables
    }
    discovered: dict[str, dict[Any, Any]] = {c: {} for c in shared_cols}
    for g_cols, (fd_tbl, _) in fd_tables.items():
        rows = _fetch_fd_group_batch_rows(cur, g_cols, fd_tbl, batch_tbl, batch_where)
        _merge_fd_batch_rows(g_cols, rows, loaded[g_cols], shared_cols, discovered)
    for _ in range(len(fd_tables) - 1 if shared_cols else 0):
        grew = False
        for g_cols, (fd_tbl, _) in fd_tables.items():
            if any(c in shared_cols and discovered[c] for c in g_cols):
                rows = _fetch_fd_group_batch_rows(cur, g_cols, fd_tbl, batch_tbl, batch_where, discovered)
                grew = _merge_fd_batch_rows(g_cols, rows, loaded[g_cols], shared_cols, discovered) or grew
        if not grew:
            break
    return {
        g_cols: _FDGroupIndex(
            [tup for tup, _ in loaded[g_cols].values()],
            len(g_cols),
            global_min=global_min,
            tuple_freqs={fk: freq for fk, (_, freq) in loaded[g_cols].items()},
        )
        for g_cols, (_, global_min) in fd_tables.items()
    }
