"""Incremental cluster tombstone classification and sequential drift telemetry persistence."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental_common import _normalize_uid_col_sql, _table_exists
from fused_engine.cluster.incremental_drift import (
    DriftMonitorStep,
    SequentialEC2STMonitor,
    compute_prior_shift_bits,
    update_online_em_m_gated,
)
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import ClusterTombstone, resolve_model_version

from .edges import _nonempty_temp_table

if TYPE_CHECKING:
    import duckdb

    from fused_engine.storage.store import ProjectStore


def _compute_overlay_tombstones(
    con: duckdb.DuckDBPyConnection, *, is_ms: bool, source_canon_map: Mapping[str, str] | None
) -> list[tuple[str, str | None, str]]:
    if not _table_exists(con, "_fused_inc_base") or not _nonempty_temp_table(con, "_fused_inc_overlay"):
        return []
    use_cmp = is_ms or bool(source_canon_map)
    uid_eq = (
        f"{_normalize_uid_col_sql('b.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)} = {_normalize_uid_col_sql('o.unique_id', source_canon_map, lower_pfx=True, is_ms=is_ms)}"
        if use_cmp
        else "CAST(b.unique_id AS VARCHAR) = o.unique_id"
    )
    rows = con.execute(
        f"WITH touched AS (SELECT DISTINCT CAST(b.cluster_id AS VARCHAR) AS old_cid FROM _fused_inc_base b JOIN _fused_inc_overlay o ON {uid_eq}) "  # noqa: S608
        f"SELECT CAST(b.cluster_id AS VARCHAR) AS old_cid, COALESCE(o.cluster_id, CAST(b.cluster_id AS VARCHAR)) AS new_cid "
        f"FROM _fused_inc_base b JOIN touched t ON CAST(b.cluster_id AS VARCHAR) = t.old_cid LEFT JOIN _fused_inc_overlay o ON {uid_eq}"
    ).fetchall()
    by_old: dict[str, set[str]] = {}
    for old_c, new_c in rows:
        if old_c is not None:
            by_old.setdefault(str(old_c), set()).add(str(new_c))
    return classify_tombstone_events(by_old)


def classify_tombstone_events(by_old: Mapping[str, set[str]]) -> list[tuple[str, str | None, str]]:
    out: list[tuple[str, str | None, str]] = []
    for old_cid, new_set in sorted(by_old.items()):
        new_cids = sorted(new_set)
        if not new_cids:
            out.append((old_cid, None, "retire"))
        elif len(new_cids) == 1 and new_cids[0] != old_cid:
            out.append((old_cid, new_cids[0], "merge"))
        elif len(new_cids) >= 2:
            out.extend((old_cid, ncid, "split") for ncid in new_cids if ncid != old_cid)
    return out


def _persist_tombstones_and_drift_atomic(
    store: ProjectStore,
    tombstones: Sequence[tuple[str, str | None, str]],
    drift_telemetry: dict[str, Any] | None,
    *,
    batch_id: str,
    model_version: str,
) -> tuple[list[int], bool]:
    if (not tombstones and drift_telemetry is None) or not hasattr(store, "uow"):
        return [], False
    created_ids: list[int] = []
    drift_written = False

    @retriable_uow()
    def _save() -> None:
        nonlocal drift_written
        created_ids.clear()
        drift_written = False
        with store.uow() as session:
            for old_cid, new_cid, evt in tombstones:
                row = ClusterTombstone(
                    old_cluster_id=old_cid, new_cluster_id=new_cid, event_type=evt, batch_id=batch_id
                )
                session.add(row)
                session.flush()
                created_ids.append(int(row.id))
            if drift_telemetry is not None:
                mv = resolve_model_version(session, model_version)
                if mv is not None:
                    mv.metrics_json = {**(mv.metrics_json or {}), "drift_telemetry": drift_telemetry}
                    session.add(mv)
                    drift_written = True

    _save()
    return created_ids, drift_written


def _fetch_edge_drift_vectors(
    con: duckdb.DuckDBPyConnection, table_name: str, *, limit: int = 2000
) -> list[list[float]]:
    if not _table_exists(con, table_name):
        return []
    cols = {c.lower() for c in su.describe_cols(con, table_name)}
    if "match_weight" not in cols:
        return []
    mp_sql = (
        "COALESCE(match_probability, 1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0))))"
        if "match_probability" in cols
        else "1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0)))"
    )
    rows = con.execute(
        f"SELECT CAST(match_weight AS DOUBLE), CAST({mp_sql} AS DOUBLE) FROM {su.escape_identifier(table_name)} WHERE match_weight IS NOT NULL AND isfinite(match_weight) LIMIT {int(limit)}"  # noqa: S608
    ).fetchall()
    return [
        [float(r[0]), min(1.0, max(0.0, float(r[1])))]
        for r in rows
        if r[0] is not None and r[1] is not None and math.isfinite(float(r[0])) and math.isfinite(float(r[1]))
    ]


def _load_prev_drift_state(store: ProjectStore, model_version: str) -> dict[str, Any] | None:
    if not hasattr(store, "get_sqlite_session"):
        return None
    with contextlib.suppress(Exception), store.get_sqlite_session() as sess:
        mv = resolve_model_version(sess, model_version)
        if mv is not None and (mj := mv.metrics_json) and isinstance(dt := mj.get("drift_telemetry"), Mapping):
            return dict(dt)
    return None


def _count_relation_rows(con: duckdb.DuckDBPyConnection, table_name: str) -> int:
    if not _table_exists(con, table_name):
        return 0
    row = con.execute(f"SELECT COUNT(*) FROM {su.escape_identifier(table_name)}").fetchone()  # noqa: S608
    return int(row[0]) if row and row[0] is not None else 0


def _posterior_weighted_match_prob(vecs: Sequence[Sequence[float]]) -> float | None:
    sum_p = sum(v[1] for v in vecs)
    if sum_p <= 0.0:
        return None
    return sum(v[1] * v[1] for v in vecs) / sum_p


def _run_drift_ec2st(
    ref_vecs: list[list[float]], batch_vecs: list[list[float]]
) -> tuple[SequentialEC2STMonitor, DriftMonitorStep]:
    if not ref_vecs:
        mon = SequentialEC2STMonitor(
            batch_vecs, feature_names=("match_weight", "match_probability"), alpha=0.05, seed=42
        )
        return mon, DriftMonitorStep(step=0, e_value=1.0, wealth=1.0, accuracy=0.5, alarmed=False)
    mon = SequentialEC2STMonitor(ref_vecs, feature_names=("match_weight", "match_probability"), alpha=0.05, seed=42)
    if len(batch_vecs) >= 2:
        mid = len(batch_vecs) // 2
        mon.update(batch_vecs[:mid])
        step_res = mon.update(batch_vecs[mid:])
    else:
        step_res = mon.update(batch_vecs)
    return mon, step_res


def _compute_drift_telemetry(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    existing_edges_table: str,
    model_version: str,
    *,
    n_base_records: int = 0,
    n_curr_records: int = 0,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    batch_vecs = _fetch_edge_drift_vectors(con, "_fused_inc_edges_overlay")
    if not batch_vecs:
        return None, None
    ref_vecs = _fetch_edge_drift_vectors(con, existing_edges_table)
    prev_raw = _load_prev_drift_state(store, model_version)
    prev = prev_raw or {}
    prev_steps = int(prev.get("steps") or 0)
    prev_log_w = float(prev.get("log_wealth") or 0.0)
    prev_alarmed = bool(prev.get("alarmed", False))
    mon, step_res = _run_drift_ec2st(ref_vecs, batch_vecs)
    total_log_w = prev_log_w + mon.log_wealth
    total_wealth = math.exp(min(total_log_w, 700.0))
    alarmed = prev_alarmed or (total_log_w >= -math.log(0.05) - 1e-12)
    obs_m = _posterior_weighted_match_prob(batch_vecs)
    ref_m = _posterior_weighted_match_prob(ref_vecs) if ref_vecs else None
    raw_m_hat = prev.get("online_em_m_hat")
    prev_m_hat = (
        float(raw_m_hat)
        if isinstance(raw_m_hat, (int, float))
        else (ref_m if ref_m is not None else (obs_m if obs_m is not None else 0.0))
    )
    m_new, em_accepted = update_online_em_m_gated(prev_m_hat, obs_m if obs_m is not None else 0.0, prev_steps)
    telemetry: dict[str, Any] = {
        "steps": prev_steps + 1,
        "e_value": round(float(step_res.e_value), 6),
        "wealth": round(float(total_wealth), 6),
        "log_wealth": round(float(total_log_w), 6),
        "alarm_threshold": round(float(mon.alarm_threshold), 4),
        "accuracy": round(float(step_res.accuracy), 4),
        "alarmed": alarmed,
        "online_em_m_hat": round(float(m_new), 6),
        "online_em_accepted": bool(em_accepted),
        "prior_shift_bits": round(float(compute_prior_shift_bits(n_base_records, n_curr_records)), 4),
        "top_drift_features": [
            {"feature": name, "weight": round(float(w), 4)} for name, w in mon.top_drift_features(k=2)
        ],
        "updated_at": datetime.now(UTC).isoformat(),
    }
    return telemetry, prev_raw
