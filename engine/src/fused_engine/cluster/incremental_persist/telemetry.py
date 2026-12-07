"""Incremental cluster tombstone classification and sequential drift telemetry persistence."""

from __future__ import annotations

import contextlib
import math
import random
import re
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
from fused_engine.storage.models import ClusterTombstone, canonical_model_version_id, resolve_model_version

from .edges import _nonempty_temp_table

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb

    from fused_engine.storage.store import ProjectStore

_MAX_DRIFT_REF_SNAPSHOT = 4000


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


def _edge_drift_order_sql(raw_cols: Sequence[str], mp_sql: str, seed: int) -> str:
    col_low = {c.lower() for c in raw_cols}
    ul = su.resolve_pair_id_col(raw_cols, "l")
    ur = su.resolve_pair_id_col(raw_cols, "r")
    if ul and ur:
        if {"source_dataset_l", "source_dataset_r"} <= col_low:
            kl = f"COALESCE(CAST(source_dataset_l AS VARCHAR), '') || ':' || COALESCE(CAST({su.escape_identifier(ul)} AS VARCHAR), '')"
            kr = f"COALESCE(CAST(source_dataset_r AS VARCHAR), '') || ':' || COALESCE(CAST({su.escape_identifier(ur)} AS VARCHAR), '')"
        else:
            kl = f"COALESCE(CAST({su.escape_identifier(ul)} AS VARCHAR), '')"
            kr = f"COALESCE(CAST({su.escape_identifier(ur)} AS VARCHAR), '')"
        lo, hi = f"LEAST({kl}, {kr})", f"GREATEST({kl}, {kr})"
        return f"ORDER BY hash({int(seed)}::BIGINT, {lo}, {hi}), {lo}, {hi}"
    return (
        f"ORDER BY hash({int(seed)}::BIGINT, CAST(match_weight AS DOUBLE), CAST({mp_sql} AS DOUBLE)), "
        f"CAST(match_weight AS DOUBLE), CAST({mp_sql} AS DOUBLE)"
    )


def _count_valid_edge_drift_rows(con: duckdb.DuckDBPyConnection, table_name: str) -> int:
    if not _table_exists(con, table_name):
        return 0
    cols = {c.lower() for c in su.describe_cols(con, table_name)}
    if "match_weight" not in cols:
        return 0
    row = con.execute(
        f"SELECT COUNT(*) FROM {su.escape_identifier(table_name)} WHERE match_weight IS NOT NULL AND isfinite(match_weight)"  # noqa: S608
    ).fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _fetch_edge_drift_vectors(
    con: duckdb.DuckDBPyConnection, table_name: str, *, limit: int = 2000, offset: int = 0, seed: int = 42
) -> list[list[float]]:
    if not _table_exists(con, table_name) or limit <= 0 or offset < 0:
        return []
    raw_cols = su.describe_cols(con, table_name)
    cols = {c.lower() for c in raw_cols}
    if "match_weight" not in cols:
        return []
    mp_sql = (
        "COALESCE(match_probability, 1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0))))"
        if "match_probability" in cols
        else "1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0)))"
    )
    order_sql = _edge_drift_order_sql(raw_cols, mp_sql, seed)
    off_sql = f" OFFSET {int(offset)}" if offset > 0 else ""
    rows = con.execute(
        f"SELECT CAST(match_weight AS DOUBLE), CAST({mp_sql} AS DOUBLE) "  # noqa: S608
        f"FROM {su.escape_identifier(table_name)} "
        f"WHERE match_weight IS NOT NULL AND isfinite(match_weight) AND isfinite({mp_sql}) "
        f"{order_sql} LIMIT {int(limit)}{off_sql}"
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


def _parse_finite_vec2(vals: object, *, positive: bool = False) -> list[float] | None:
    if not isinstance(vals, list) or len(vals) != 2:
        return None
    out: list[float] = []
    for x in vals:
        if not isinstance(x, (int, float)) or isinstance(x, bool):
            return None
        fx = float(x)
        if not math.isfinite(fx) or (positive and fx <= 0.0):
            return None
        out.append(fx)
    return out


def _extract_persisted_ec2st_state(prev: Mapping[str, Any]) -> dict[str, Any] | None:
    if not prev.get("fitted"):
        return None
    theta = _parse_finite_vec2(prev.get("theta"))
    means = _parse_finite_vec2(prev.get("means"))
    scales = _parse_finite_vec2(prev.get("scales"), positive=True)
    bias, ref_off, ref_tr = prev.get("bias"), prev.get("ref_offset"), prev.get("ref_train_count")
    if (
        theta is None
        or means is None
        or scales is None
        or not isinstance(bias, (int, float))
        or isinstance(bias, bool)
        or not math.isfinite(float(bias))
        or not isinstance(ref_off, int)
        or isinstance(ref_off, bool)
        or not isinstance(ref_tr, int)
        or isinstance(ref_tr, bool)
        or ref_off < 0
        or ref_tr < 1
    ):
        return None
    return {
        "theta": theta,
        "bias": float(bias),
        "means": means,
        "scales": scales,
        "ref_offset": ref_off,
        "ref_train_count": ref_tr,
        "fitted": True,
    }


def _run_drift_ec2st(
    ref_vecs: list[list[float]],
    batch_vecs: list[list[float]],
    *,
    seed: int = 42,
    prev_state: Mapping[str, Any] | None = None,
    eval_ref_vecs: Sequence[Sequence[float]] | None = None,
) -> tuple[SequentialEC2STMonitor, DriftMonitorStep]:
    feat_names = ("match_weight", "match_probability")
    if prev_state is not None and prev_state.get("fitted"):
        train_pool = ref_vecs if ref_vecs else batch_vecs
        mon = SequentialEC2STMonitor(train_pool, feature_names=feat_names, alpha=0.05, seed=seed, split_reference=False)
        mon.restore_state(prev_state)
        mon.log_wealth, mon.wealth = 0.0, 1.0
        return mon, mon.step_disjoint(batch_vecs, eval_ref_vecs or ())
    if not ref_vecs:
        mon = SequentialEC2STMonitor(batch_vecs, feature_names=feat_names, alpha=0.05, seed=seed, split_reference=False)
        return mon, DriftMonitorStep(step=0, e_value=1.0, wealth=1.0, accuracy=0.5, alarmed=False)
    shuffled = list(batch_vecs)
    random.Random(seed).shuffle(shuffled)
    if eval_ref_vecs is not None:
        mon = SequentialEC2STMonitor(ref_vecs, feature_names=feat_names, alpha=0.05, seed=seed, split_reference=False)
        if len(shuffled) >= 2:
            mid = len(shuffled) // 2
            mon.step_disjoint(shuffled[:mid], ())
            return mon, mon.step_disjoint(shuffled[mid:], eval_ref_vecs)
        return mon, mon.step_disjoint(shuffled, ())
    mon = SequentialEC2STMonitor(ref_vecs, feature_names=feat_names, alpha=0.05, seed=seed)
    if len(shuffled) >= 2:
        mid = len(shuffled) // 2
        mon.update(shuffled[:mid])
        return mon, mon.update(shuffled[mid:])
    return mon, mon.update(shuffled)


def _drift_ref_safe_ver(model_version: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", canonical_model_version_id(model_version))


def _drift_ref_parquet_path(store: ProjectStore, model_version: str) -> Path:
    cache_dir = getattr(store, "cache_dir", store.project_dir / "cache")
    return cache_dir / f"drift_ref_{_drift_ref_safe_ver(model_version)}.parquet"


def _drift_ref_inmem_table(model_version: str) -> str:
    return f"_fused_drift_ref_{_drift_ref_safe_ver(model_version)}"


def _snapshot_baseline_drift_refs(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    existing_edges_table: str,
    model_version: str,
    *,
    seed: int,
    backup: Any = None,
) -> int:
    if not _table_exists(con, existing_edges_table):
        return 0
    raw_cols = su.describe_cols(con, existing_edges_table)
    cols = {c.lower() for c in raw_cols}
    if "match_weight" not in cols:
        return 0
    mp_sql = (
        "COALESCE(match_probability, 1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0))))"
        if "match_probability" in cols
        else "1.0 / (1.0 + POW(2.0, -COALESCE(match_weight, 0.0)))"
    )
    order_sql = _edge_drift_order_sql(raw_cols, mp_sql, seed)
    snap_sql = (
        "SELECT (ROW_NUMBER() OVER () - 1)::BIGINT AS idx, mw, mp FROM ("  # noqa: S608
        f"SELECT CAST(match_weight AS DOUBLE) AS mw, "
        f"LEAST(1.0::DOUBLE, GREATEST(0.0::DOUBLE, CAST({mp_sql} AS DOUBLE))) AS mp "
        f"FROM {su.escape_identifier(existing_edges_table)} "
        f"WHERE match_weight IS NOT NULL AND isfinite(match_weight) AND isfinite({mp_sql}) "
        f"{order_sql} LIMIT {_MAX_DRIFT_REF_SNAPSHOT})"
    )
    if not getattr(store, "in_memory", True):
        cnt = _count_valid_edge_drift_rows(con, existing_edges_table)
        if cnt <= 0:
            return 0
        snap_pq = _drift_ref_parquet_path(store, model_version)
        if backup is not None:
            backup.stage_parquet(snap_pq)
        return int(su.copy_parquet_atomic(con, snap_sql, snap_pq))
    snap_tbl = _drift_ref_inmem_table(model_version)
    q_snap = su.escape_identifier(snap_tbl)
    con.execute(f"CREATE OR REPLACE TABLE {q_snap} AS {snap_sql}")
    row = con.execute(f"SELECT COUNT(*) FROM {q_snap}").fetchone()  # noqa: S608
    cnt = int(row[0]) if row and row[0] is not None else 0
    if cnt <= 0:
        su.drop_rel(con, snap_tbl)
        return 0
    if backup is not None:
        backup.created_drift_ref_table = snap_tbl
    return cnt


def _read_drift_ref_slice(
    con: duckdb.DuckDBPyConnection, store: ProjectStore, model_version: str, *, start: int, count: int
) -> list[list[float]]:
    if count <= 0 or start < 0:
        return []
    end = start + count
    if not getattr(store, "in_memory", True):
        snap_pq = _drift_ref_parquet_path(store, model_version)
        if not snap_pq.is_file():
            return []
        rows = con.execute(
            "SELECT mw, mp FROM read_parquet(?) WHERE idx >= ? AND idx < ? ORDER BY idx", [str(snap_pq), start, end]
        ).fetchall()
    else:
        snap_tbl = _drift_ref_inmem_table(model_version)
        if not _table_exists(con, snap_tbl):
            return []
        rows = con.execute(
            f"SELECT mw, mp FROM {su.escape_identifier(snap_tbl)} WHERE idx >= ? AND idx < ? ORDER BY idx",  # noqa: S608
            [start, end],
        ).fetchall()
    return [[float(r[0]), min(1.0, max(0.0, float(r[1])))] for r in rows if r[0] is not None and r[1] is not None]


def _fetch_disjoint_drift_refs(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    existing_edges_table: str,
    model_version: str,
    n_batch: int,
    *,
    seed: int,
    prev_state: Mapping[str, Any] | None,
    backup: Any = None,
) -> tuple[list[list[float]], list[list[float]], int, int]:
    if prev_state is not None:
        n_train = int(prev_state["ref_train_count"])
        ref_off = int(prev_state["ref_offset"])
        ref_train = _read_drift_ref_slice(con, store, model_version, start=0, count=n_train)
        eval_ref = _read_drift_ref_slice(con, store, model_version, start=ref_off, count=n_batch)
        return ref_train, eval_ref, n_train, ref_off + len(eval_ref)
    ref_total = _snapshot_baseline_drift_refs(con, store, existing_edges_table, model_version, seed=seed, backup=backup)
    if ref_total == 0:
        return [], [], 0, 0
    if ref_total == 1:
        return _read_drift_ref_slice(con, store, model_version, start=0, count=1), [], 1, 1
    n_train = min(1000, ref_total // 2)
    ref_train = _read_drift_ref_slice(con, store, model_version, start=0, count=n_train)
    eval_need = n_batch - (n_batch // 2) if n_batch >= 2 else 0
    eval_ref = _read_drift_ref_slice(con, store, model_version, start=n_train, count=eval_need)
    return ref_train, eval_ref, n_train, n_train + len(eval_ref)


def _resolve_online_em_update(
    prev: Mapping[str, Any],
    batch_vecs: Sequence[Sequence[float]],
    ref_train: Sequence[Sequence[float]],
    prev_steps: int,
) -> tuple[float, bool]:
    obs_m = _posterior_weighted_match_prob(batch_vecs)
    ref_m = _posterior_weighted_match_prob(ref_train) if ref_train else None
    raw_m_hat = prev.get("online_em_m_hat")
    prev_m_hat = (
        float(raw_m_hat)
        if isinstance(raw_m_hat, (int, float)) and not isinstance(raw_m_hat, bool)
        else (ref_m if ref_m is not None else (obs_m if obs_m is not None else 0.0))
    )
    if obs_m is None:
        return prev_m_hat, False
    return update_online_em_m_gated(prev_m_hat, obs_m, prev_steps)


def _compute_drift_telemetry(
    con: duckdb.DuckDBPyConnection,
    store: ProjectStore,
    existing_edges_table: str,
    model_version: str,
    *,
    n_base_records: int = 0,
    n_curr_records: int = 0,
    seed: int = 42,
    backup: Any = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    batch_vecs = _fetch_edge_drift_vectors(con, "_fused_inc_edges_overlay", seed=seed)
    if not batch_vecs:
        return None, None
    prev_raw = _load_prev_drift_state(store, model_version)
    prev = prev_raw or {}
    prev_steps = int(prev.get("steps") or 0)
    prev_log_w = float(prev.get("log_wealth") or 0.0)
    prev_alarmed = bool(prev.get("alarmed", False))
    prev_state = _extract_persisted_ec2st_state(prev)
    raw_base = prev.get("n_base_records")
    eff_base = (
        int(raw_base)
        if isinstance(raw_base, int) and not isinstance(raw_base, bool) and raw_base > 0
        else int(n_base_records)
    )
    ref_train, eval_ref, n_train, new_ref_off = _fetch_disjoint_drift_refs(
        con,
        store,
        existing_edges_table,
        model_version,
        len(batch_vecs),
        seed=seed,
        prev_state=prev_state,
        backup=backup,
    )
    mon, step_res = _run_drift_ec2st(
        ref_train, batch_vecs, seed=seed + prev_steps, prev_state=prev_state, eval_ref_vecs=eval_ref
    )
    total_log_w = prev_log_w + mon.log_wealth
    total_wealth = math.exp(min(total_log_w, 700.0))
    alarmed = prev_alarmed or (total_log_w >= -math.log(0.05) - 1e-12)
    m_new, em_accepted = _resolve_online_em_update(prev, batch_vecs, ref_train, prev_steps)
    state = mon.export_state()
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
        "prior_shift_bits": round(float(compute_prior_shift_bits(eff_base, n_curr_records)), 4),
        "n_base_records": eff_base,
        "theta": state["theta"],
        "bias": state["bias"],
        "means": state["means"],
        "scales": state["scales"],
        "ref_offset": new_ref_off,
        "ref_train_count": n_train,
        "fitted": bool(state["fitted"] and n_train > 0),
        "top_drift_features": [
            {"feature": name, "weight": round(float(w), 4)} for name, w in mon.top_drift_features(k=2)
        ],
        "updated_at": datetime.now(UTC).isoformat(),
    }
    return telemetry, prev_raw
