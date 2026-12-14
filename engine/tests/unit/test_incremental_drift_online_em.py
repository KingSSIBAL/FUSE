"""Unit and property tests for Stack E: Hungarian cluster-ID stability, Sequential E-C2ST drift, and Gated Online EM."""

from __future__ import annotations

import itertools
import math
import random
from typing import TYPE_CHECKING, Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.cluster import incremental as inc_mod
from fused_engine.cluster.incremental import (
    SequentialEC2STMonitor,
    compute_prior_shift_bits,
    match_cluster_ids_hungarian,
    update_online_em_m_gated,
)
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from pathlib import Path


def _sample_gamma_batch(rng: random.Random, n: int, *, drift: bool = False) -> list[list[float]]:
    rows: list[list[float]] = []
    for _ in range(n):
        g0 = 2.0 if (drift and rng.random() < 0.85) else float(rng.choice((0, 1, 2)))
        g1 = float(rng.choice((0, 1, 2)))
        g2 = float(rng.choice((0, 1, 2)))
        g3 = 0.0 if (drift and rng.random() < 0.85) else float(rng.choice((0, 1, 2)))
        g4 = float(rng.choice((0, 1, 2)))
        rows.append([g0, g1, g2, g3, g4])
    return rows


def test_ec2st_consume_slice_and_restore_state_boundaries() -> None:
    """Cover _consume_eval_slice exhaustion/bounds and restore_state validation/defaults."""
    mon = SequentialEC2STMonitor([[float(i), 0.0] for i in range(12)], seed=1)
    assert mon.pool_exhausted is False
    assert mon._consume_eval_slice(0) == []
    assert mon._consume_eval_slice(-1) == []
    assert mon._eval_cursor == 0
    assert mon._consume_eval_slice(2) == mon._ref_eval[0:2]
    assert mon._consume_eval_slice(2) == mon._ref_eval[2:4]
    assert mon._eval_cursor == 4
    assert mon._consume_eval_slice(5) == mon._ref_eval[4:6]
    assert mon.pool_exhausted is True
    assert mon._consume_eval_slice(1) == []
    mon._eval_cursor = 7
    assert mon.pool_exhausted is True
    assert mon._consume_eval_slice(1) == []

    base_state = mon.export_state()
    for bad_scales in ([0.0, 1.0], [-0.5, 1.0]):
        with pytest.raises(ValueError, match="scales"):
            mon.restore_state({**base_state, "scales": bad_scales})
    with pytest.raises(ValueError, match="eval_cursor"):
        mon.restore_state({**base_state, "eval_cursor": -1})
    minimal_state = {"theta": [1.0, 0.0], "bias": 0.0, "means": [0.0, 0.0], "scales": [1.0, 1.0]}
    mon.restore_state(minimal_state)
    assert mon._eval_cursor == 0
    assert mon._fitted is True
    mon.restore_state({**minimal_state, "eval_cursor": 2, "log_wealth": 750.0})
    assert mon._eval_cursor == 2
    assert mon.wealth == pytest.approx(math.exp(700.0))


def test_ec2st_step_disjoint_clamps_ordering_and_alarm_boundary() -> None:
    """Cover step_disjoint empty/unfitted paths, unshuffled k==len(batch), exp(700) clamps, and exact alarm boundary."""
    minimal_state = {"theta": [1.0, 0.0], "bias": 0.0, "means": [0.0, 0.0], "scales": [1.0, 1.0]}
    mon = SequentialEC2STMonitor([[0.0, 0.0]] * 4, split_reference=False, seed=1)
    with pytest.raises(ValueError, match="vector"):
        mon.step_disjoint([], [[1.0]])
    s_empty = mon.step_disjoint([], [[1.0, 1.0]])
    assert (s_empty.step, s_empty.e_value, s_empty.accuracy, s_empty.alarmed) == (mon.steps, 1.0, 0.5, mon.alarmed)
    assert s_empty.wealth == pytest.approx(mon.wealth)
    assert mon._evaluate_and_update_wealth([], []) == (1.0, 0.5)

    s_init = mon.step_disjoint([[0.0, 0.0]], [])
    assert (s_init.step, s_init.e_value, s_init.accuracy) == (1, 1.0, 0.5)
    mon.restore_state({**minimal_state, "fitted": True, "steps": 0, "log_wealth": 0.0, "alarmed": False})
    n_ord = 2800
    batch_ord = [[0.0, 0.0] if i % 2 == 0 else [25.0, 0.0] for i in range(n_ord)]
    ref_ord = [[-5.0, 0.0] if i % 2 == 0 else [20.0, 0.0] for i in range(n_ord)]
    s_ord = mon.step_disjoint(batch_ord, ref_ord)
    assert s_ord.step == 1
    assert s_ord.accuracy == pytest.approx(1.0)
    assert s_ord.e_value == pytest.approx(math.exp(700.0))
    assert mon.wealth == pytest.approx(math.exp(700.0))

    mon_sub = SequentialEC2STMonitor([[0.0, 0.0]] * 4, alpha=0.5, alternatives=(0.75,), split_reference=False, seed=1)
    mon_sub.restore_state({**minimal_state, "fitted": True, "steps": 0, "log_wealth": 0.0, "alarmed": False})
    assert mon_sub.step_disjoint([[1.0, 0.0]], [[0.0, 0.0]]).alarmed is False
    mon_eq = SequentialEC2STMonitor(
        [[0.0, 0.0]] * 4, alpha=2.0 / 3.0, alternatives=(0.75,), split_reference=False, seed=1
    )
    mon_eq.restore_state({**minimal_state, "fitted": True, "steps": 0, "log_wealth": 0.0, "alarmed": False})
    assert mon_eq.step_disjoint([[1.0, 0.0]], [[0.0, 0.0]]).alarmed is True


def test_telemetry_vec2_and_persisted_state_validation() -> None:
    """Cover _parse_finite_vec2 and _extract_persisted_ec2st_state validation branches."""
    from fused_engine.cluster.incremental_persist import telemetry as telem_mod

    assert telem_mod._parse_finite_vec2((1.0, 2.0)) is None
    assert telem_mod._parse_finite_vec2([1.0]) is None
    assert telem_mod._parse_finite_vec2([True, 1.0]) is None
    assert telem_mod._parse_finite_vec2([float("nan"), 1.0]) is None
    assert telem_mod._parse_finite_vec2([0.0, 1.0], positive=False) == [0.0, 1.0]
    assert telem_mod._parse_finite_vec2([0.0, 1.0], positive=True) is None
    assert telem_mod._parse_finite_vec2([-1.0, 1.0], positive=True) is None

    assert telem_mod._extract_persisted_ec2st_state({"fitted": False}) is None
    valid_p = {
        "fitted": True,
        "theta": [0.1, 0.2],
        "means": [0.0, 0.5],
        "scales": [1.0, 2.0],
        "bias": 0.0,
        "ref_offset": 0,
        "ref_train_count": 1,
    }
    ext_ok = telem_mod._extract_persisted_ec2st_state(valid_p)
    assert ext_ok is not None
    assert ext_ok["fitted"] is True
    for key, bad_val in (
        ("theta", [1.0]),
        ("means", [1.0]),
        ("scales", [0.0, 1.0]),
        ("bias", True),
        ("bias", float("inf")),
        ("ref_offset", True),
        ("ref_offset", -1),
        ("ref_train_count", True),
        ("ref_train_count", 0),
    ):
        assert telem_mod._extract_persisted_ec2st_state({**valid_p, key: bad_val}) is None


def test_telemetry_edge_fetch_and_run_ec2st_unit() -> None:
    """Cover telemetry edge drift SQL/fetch/count bounds and _run_drift_ec2st fallback branches."""
    import duckdb

    from fused_engine.cluster.incremental_persist import telemetry as telem_mod

    valid_p = {
        "fitted": True,
        "theta": [0.1, 0.2],
        "means": [0.0, 0.5],
        "scales": [1.0, 2.0],
        "bias": 0.0,
        "ref_offset": 0,
        "ref_train_count": 1,
    }
    con = duckdb.connect(":memory:")
    try:
        assert telem_mod._count_valid_edge_drift_rows(con, "missing_tbl") == 0
        assert telem_mod._fetch_edge_drift_vectors(con, "missing_tbl") == []
        con.execute("CREATE TABLE no_mw (id VARCHAR); INSERT INTO no_mw VALUES ('a')")
        assert telem_mod._count_valid_edge_drift_rows(con, "no_mw") == 0
        assert telem_mod._fetch_edge_drift_vectors(con, "no_mw") == []
        con.execute(
            "CREATE TABLE edge_only_mw (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO edge_only_mw VALUES ('u1','u2',1.0),('u3','u4',2.0),('u5','u6',3.0),('u7','u8',NULL),('u9','u10','nan'::DOUBLE);"
        )
        assert telem_mod._count_valid_edge_drift_rows(con, "edge_only_mw") == 3
        assert telem_mod._fetch_edge_drift_vectors(con, "edge_only_mw", limit=0) == []
        assert telem_mod._fetch_edge_drift_vectors(con, "edge_only_mw", limit=-1) == []
        assert telem_mod._fetch_edge_drift_vectors(con, "edge_only_mw", limit=1, offset=-1) == []
        all_v = telem_mod._fetch_edge_drift_vectors(con, "edge_only_mw", limit=3, offset=0, seed=7)
        assert telem_mod._fetch_edge_drift_vectors(con, "edge_only_mw", limit=1, offset=1, seed=7) == [all_v[1]]
        assert "LEAST(" in telem_mod._edge_drift_order_sql(["unique_id_l", "unique_id_r", "match_weight"], "0.5", 7)
        assert "source_dataset_l" in telem_mod._edge_drift_order_sql(
            ["source_dataset_l", "source_dataset_r", "unique_id_l", "unique_id_r", "match_weight"], "0.5", 7
        )
        assert "CAST(match_weight" in telem_mod._edge_drift_order_sql(["match_weight"], "0.5", 7)

        mon_pf, st_pf = telem_mod._run_drift_ec2st(
            [], [[10.0, 0.99], [11.0, 0.99]], prev_state=valid_p, eval_ref_vecs=[[-10.0, 0.01], [-11.0, 0.01]]
        )
        assert (mon_pf.steps, mon_pf.wealth, round(st_pf.accuracy, 4)) == (1, mon_pf.wealth, 1.0)
        assert st_pf.e_value > 1.0
        assert telem_mod._run_drift_ec2st([], [[1.0, 0.9]], prev_state=valid_p, eval_ref_vecs=())[0].wealth == 1.0
        mon_nr, st_nr = telem_mod._run_drift_ec2st([], [[1.0, 0.9], [2.0, 0.95]])
        assert (st_nr.step, st_nr.e_value, mon_nr.alarmed, len(mon_nr._ref_eval)) == (0, 1.0, False, 0)
        mon_ev4, st_ev4 = telem_mod._run_drift_ec2st(
            [[0.0, 0.5], [1.0, 0.6], [0.2, 0.55], [0.8, 0.65]],
            [[2.0, 0.9], [2.1, 0.91], [2.2, 0.92], [2.3, 0.93]],
            eval_ref_vecs=[[0.0, 0.5], [0.1, 0.5]],
        )
        assert (st_ev4.step, len(mon_ev4._ref_eval)) == (2, 0)
        mon_n4, st_n4 = telem_mod._run_drift_ec2st(
            [[0.0, 0.5], [1.0, 0.6], [0.2, 0.55], [0.8, 0.65]], [[2.0, 0.9], [2.1, 0.91], [2.2, 0.92], [2.3, 0.93]]
        )
        assert (st_n4.step, len(mon_n4._ref_eval)) == (2, 2)
    finally:
        con.close()


def test_telemetry_snapshot_slice_and_empty_assignments_rb(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _fetch_disjoint_drift_refs (0/1/odd/12), _read_drift_ref_slice bounds/clamps, and empty-assignment rollback."""
    import duckdb

    from fused_engine import sqlutil as su
    from fused_engine.cluster.incremental_persist import backup as backup_mod
    from fused_engine.cluster.incremental_persist import persist_incremental_results
    from fused_engine.cluster.incremental_persist import telemetry as telem_mod
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    con = duckdb.connect(":memory:")
    try:
        with ProjectStore(":memory:") as store_mem:
            store_mem.initialize_layout("TelemMem")
            with store_mem.uow() as sess:
                sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
            assert telem_mod._read_drift_ref_slice(con, store_mem, "v0001", start=0, count=0) == []
            assert telem_mod._read_drift_ref_slice(con, store_mem, "v0001", start=-1, count=1) == []
            assert telem_mod._read_drift_ref_slice(con, store_mem, "v0001", start=0, count=2) == []
            assert telem_mod._snapshot_baseline_drift_refs(con, store_mem, "missing_tbl", "v0001", seed=42) == 0
            con.execute(
                "CREATE TABLE bad_ref (match_weight DOUBLE); INSERT INTO bad_ref VALUES (NULL), ('nan'::DOUBLE)"
            )
            assert telem_mod._fetch_disjoint_drift_refs(
                con, store_mem, "bad_ref", "v0001", 3, seed=42, prev_state=None
            ) == ([], [], 0, 0)
            con.execute("CREATE TABLE one_ref (match_weight DOUBLE); INSERT INTO one_ref VALUES (1.5)")
            rt1, ev1, ntr1, off1 = telem_mod._fetch_disjoint_drift_refs(
                con, store_mem, "one_ref", "v0001", 3, seed=42, prev_state=None
            )
            assert (len(rt1), ev1, ntr1, off1) == (1, [], 1, 1)
            con.execute("CREATE TABLE twelve_ref AS SELECT i::DOUBLE AS match_weight FROM range(12) t(i)")
            rt12, ev12, ntr12, off12 = telem_mod._fetch_disjoint_drift_refs(
                con, store_mem, "twelve_ref", "v0002", 4, seed=42, prev_state=None
            )
            assert (len(rt12), len(ev12), ntr12, off12) == (6, 2, 6, 8)
            assert telem_mod._read_drift_ref_slice(con, store_mem, "v0002", start=-1, count=3) == []
            rt_prev, ev_prev, _, _ = telem_mod._fetch_disjoint_drift_refs(
                con, store_mem, "twelve_ref", "v0002", 2, seed=42, prev_state={"ref_train_count": 6, "ref_offset": 8}
            )
            assert rt_prev == rt12
            assert len(ev_prev) == 2

            con.execute(
                "CREATE TABLE _fused_drift_ref_v0009 (idx BIGINT, mw DOUBLE, mp DOUBLE); "
                "INSERT INTO _fused_drift_ref_v0009 VALUES (0, 5.0, -0.5), (1, 5.0, 1.5), (2, 3.0, 0.25), (3, NULL, 0.5);"
            )
            no_attr_store = type("_NoInMem", (), {})()
            assert telem_mod._read_drift_ref_slice(con, no_attr_store, "v0009", start=0, count=4) == [
                [5.0, 0.0],
                [5.0, 1.0],
                [3.0, 0.25],
            ]

            con.execute(
                "CREATE TABLE scored_pairs AS SELECT 'd' AS source_dataset_l, ('b' || i)::VARCHAR AS unique_id_l, "
                "'d' AS source_dataset_r, ('c' || i)::VARCHAR AS unique_id_r, 0.0::DOUBLE AS match_weight, 0.5::DOUBLE AS match_probability FROM range(6) t(i); "
                "CREATE TABLE _fused_inc_edges_overlay AS SELECT 'd' AS source_dataset_l, 'x1' AS unique_id_l, 'x1' AS qual_uid_l, "
                "'d' AS source_dataset_r, 'y1' AS unique_id_r, 'y1' AS qual_uid_r, 5.0::DOUBLE AS match_weight, 0.99::DOUBLE AS match_probability;"
            )
            monkeypatch.setattr(
                backup_mod,
                "_persist_incremental_scored_edges",
                lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("empty_ass_rb")),
            )
            with pytest.raises(RuntimeError, match="empty_ass_rb"):
                persist_incremental_results(con, store_mem, [], [], model_version="v0001", job_id="j_empty_rb", seed=19)
            assert not su.table_exists(con, "_fused_drift_ref_v0001")
    finally:
        con.close()


def test_telemetry_disk_snapshot_empty_table(tmp_path: Path) -> None:
    """Cover on-disk _snapshot_baseline_drift_refs returning 0 without writing parquet."""
    from fused_engine.cluster.incremental_persist import telemetry as telem_mod
    from fused_engine.storage.store import ProjectStore

    with ProjectStore(tmp_path / "telem_disk_empty") as store_d:
        store_d.initialize_layout("TelemDisk")
        con_d = store_d.get_duckdb_cursor()
        try:
            con_d.execute("CREATE TABLE bad_d (match_weight DOUBLE); INSERT INTO bad_d VALUES (NULL)")
            assert telem_mod._snapshot_baseline_drift_refs(con_d, store_d, "bad_d", "v0001", seed=42) == 0
            assert not telem_mod._drift_ref_parquet_path(store_d, "v0001").is_file()
            assert telem_mod._read_drift_ref_slice(con_d, store_d, "v0001", start=0, count=2) == []
        finally:
            con_d.close()


def test_telemetry_round2_seed_default_and_prior_round(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _compute_drift_telemetry default seed=42, prev_steps+seed arithmetic, negative raw_base fallback, and 4-digit prior rounding."""
    import duckdb

    from fused_engine.cluster.incremental_persist import telemetry as telem_mod
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    con = duckdb.connect(":memory:")
    try:
        with ProjectStore(":memory:") as store:
            store.initialize_layout("TelemR2")
            with store.uow() as sess:
                sess.add(
                    ModelVersion(
                        version="v0001",
                        kind="em",
                        applied=True,
                        threshold_weight=0.0,
                        metrics_json={"drift_telemetry": {"steps": 1, "n_base_records": -5, "log_wealth": 0.0}},
                    )
                )
            con.execute(
                "CREATE TABLE _fused_inc_edges_overlay AS SELECT 1.0::DOUBLE AS match_weight, 0.8::DOUBLE AS match_probability"
            )
            seen_fetch_seeds: list[int] = []
            seen_ec2st_seeds: list[int] = []
            orig_fetch = telem_mod._fetch_edge_drift_vectors
            orig_ec2st = telem_mod._run_drift_ec2st

            def _spy_fetch(
                c: Any, tbl: str, *, limit: int = 2000, offset: int = 0, seed: int = 42
            ) -> list[list[float]]:
                seen_fetch_seeds.append(seed)
                return orig_fetch(c, tbl, limit=limit, offset=offset, seed=seed)

            def _spy_ec2st(ref_v: Any, bat_v: Any, *, seed: int = 42, **kw: Any) -> Any:
                seen_ec2st_seeds.append(seed)
                return orig_ec2st(ref_v, bat_v, seed=seed, **kw)

            monkeypatch.setattr(telem_mod, "_fetch_edge_drift_vectors", _spy_fetch)
            monkeypatch.setattr(telem_mod, "_run_drift_ec2st", _spy_ec2st)
            dt_def, _ = telem_mod._compute_drift_telemetry(
                con, store, "missing_base", "v0001", n_base_records=10, n_curr_records=70
            )
            dt_43, _ = telem_mod._compute_drift_telemetry(
                con, store, "missing_base", "v0001", n_base_records=10, n_curr_records=70, seed=43
            )
            assert seen_fetch_seeds == [42, 43]
            assert seen_ec2st_seeds == [43, 44]
            assert dt_def is not None
            assert dt_43 is not None
            assert dt_def["n_base_records"] == 10
            assert dt_def["prior_shift_bits"] == pytest.approx(-2.8074, abs=1e-6)
    finally:
        con.close()


def test_telemetry_boundary_4000_cap_default_args_and_em_fallback() -> None:
    """Cover _MAX_DRIFT_REF_SNAPSHOT=4000, n_train=1000 cap, default limit/seed, and _resolve_online_em_update fallbacks."""
    import duckdb

    from fused_engine.cluster.incremental_persist import telemetry as telem_mod
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    assert telem_mod._parse_finite_vec2([0.0, 1.0]) == [0.0, 1.0]
    assert telem_mod._parse_finite_vec2([1.0, 2.0, 3.0]) is None
    assert telem_mod._parse_finite_vec2(["x", 1.0]) is None
    assert telem_mod._parse_finite_vec2([1.0, 0.001], positive=True) == [1.0, 0.001]
    assert "CAST(match_weight" in telem_mod._edge_drift_order_sql(["unique_id_l", "match_weight"], "0.5", 7)
    assert 'CAST("unique_id_l"' in telem_mod._edge_drift_order_sql(
        ["source_dataset_l", "unique_id_l", "unique_id_r", "match_weight"], "0.5", 7
    )

    m_fb, ok_fb = telem_mod._resolve_online_em_update(
        {"online_em_m_hat": True}, [[1.0, 0.7], [-1.0, 0.3]], [[1.0, 0.5], [-1.0, 0.5]], 0
    )
    assert m_fb == pytest.approx(0.5 + (2.0**-0.6) * 0.2)
    assert ok_fb is True
    assert telem_mod._resolve_online_em_update(
        {"online_em_m_hat": True}, [[1.0, 0.9], [-1.0, 0.1]], [[1.0, 0.5], [-1.0, 0.5]], 0
    ) == (0.5, False)
    m_obs, ok_obs = telem_mod._resolve_online_em_update({}, [[1.0, 0.8], [-1.0, 0.2]], [], 0)
    assert m_obs == pytest.approx(0.8)
    assert ok_obs is True
    assert telem_mod._resolve_online_em_update({}, [[0.0, 0.0]], [], 0) == (0.0, False)

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE big_edges AS SELECT i::DOUBLE AS match_weight FROM range(4002) t(i)")
        assert len(telem_mod._fetch_edge_drift_vectors(con, "big_edges")) == 2000
        assert telem_mod._fetch_edge_drift_vectors(con, "big_edges", limit=3) == telem_mod._fetch_edge_drift_vectors(
            con, "big_edges", limit=3, offset=0, seed=42
        )
        with ProjectStore(":memory:") as store:
            store.initialize_layout("Cap4k")
            with store.uow() as sess:
                sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
                sess.add(ModelVersion(version="v0002", kind="em", applied=False, threshold_weight=0.0, metrics_json={}))
            assert telem_mod._snapshot_baseline_drift_refs(con, store, "big_edges", "v0001", seed=42) == 4000
            rt, ev, ntr, off = telem_mod._fetch_disjoint_drift_refs(
                con, store, "big_edges", "v0001", 1, seed=42, prev_state=None
            )
            assert (len(rt), len(ev), ntr, off) == (1000, 0, 1000, 1000)
            _, ev2, _, off2 = telem_mod._fetch_disjoint_drift_refs(
                con, store, "big_edges", "v0002", 2, seed=42, prev_state=None
            )
            assert (len(ev2), off2) == (1, 1001)

            con.execute(
                "CREATE TABLE _fused_inc_edges_overlay AS SELECT 1.0::DOUBLE AS match_weight, 0.8::DOUBLE AS match_probability"
            )
            dt_no_ref, _ = telem_mod._compute_drift_telemetry(
                con, store, "missing_base", "v0002", n_base_records=10, n_curr_records=20
            )
            assert dt_no_ref is not None
            assert dt_no_ref["fitted"] is False
            assert dt_no_ref["prior_shift_bits"] == pytest.approx(-1.0, abs=1e-3)
    finally:
        con.close()


def test_telemetry_ec2st_splits_and_limit_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _run_drift_ec2st split_reference=False, 1/2/5 batch chunking, and _fetch_edge_drift_vectors limit=0 guard."""
    import duckdb

    from fused_engine import sqlutil as su
    from fused_engine.cluster.incremental_persist import telemetry as telem_mod

    init_splits: list[bool] = []
    orig_init = SequentialEC2STMonitor.__init__

    def _spy_init(self: Any, *args: Any, **kwargs: Any) -> None:
        init_splits.append(bool(kwargs.get("split_reference", True)))
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(SequentialEC2STMonitor, "__init__", _spy_init)
    prev_ok = {"fitted": True, "theta": [0.1, 0.2], "means": [0.0, 0.5], "scales": [1.0, 2.0], "bias": 0.0}
    telem_mod._run_drift_ec2st([], [[1.0, 0.8], [2.0, 0.9]], prev_state=prev_ok, eval_ref_vecs=())
    assert init_splits[-1] is False

    step_calls: list[int] = []
    orig_step = SequentialEC2STMonitor.step_disjoint

    def _spy_step(self: Any, batch: Any, eval_ref: Any = ()) -> Any:
        step_calls.append(len(batch))
        return orig_step(self, batch, eval_ref)

    monkeypatch.setattr(SequentialEC2STMonitor, "step_disjoint", _spy_step)
    telem_mod._run_drift_ec2st([[0.0, 0.5], [1.0, 0.6]], [[2.0, 0.9]], eval_ref_vecs=[])
    assert step_calls == [1]

    upd_calls: list[int] = []
    orig_upd = SequentialEC2STMonitor.update

    def _spy_upd(self: Any, batch: Any) -> Any:
        upd_calls.append(len(batch))
        return orig_upd(self, batch)

    monkeypatch.setattr(SequentialEC2STMonitor, "update", _spy_upd)
    telem_mod._run_drift_ec2st([[0.0, 0.5], [1.0, 0.6]], [[2.0, 0.9], [2.1, 0.91]])
    assert upd_calls == [1, 1]
    upd_calls.clear()
    telem_mod._run_drift_ec2st([[0.0, 0.5], [1.0, 0.6]], [[float(i), 0.9] for i in range(5)])
    assert upd_calls == [2, 3]

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE two_rows AS SELECT i::DOUBLE AS match_weight FROM range(2) t(i)")
        desc_calls = 0
        orig_desc = su.describe_cols

        def _spy_desc(c: Any, tbl: str) -> list[str]:
            nonlocal desc_calls
            desc_calls += 1
            return orig_desc(c, tbl)

        monkeypatch.setattr(su, "describe_cols", _spy_desc)
        assert telem_mod._fetch_edge_drift_vectors(con, "two_rows", limit=0) == []
        assert desc_calls == 0
    finally:
        con.close()


def test_telemetry_fitted_and_raw_base_bounds() -> None:
    """Cover _compute_drift_telemetry fitted & n_base_records boundaries and no-match_weight snapshot."""
    import duckdb

    from fused_engine.cluster.incremental_persist import telemetry as telem_mod
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE no_mw_snap (id VARCHAR); INSERT INTO no_mw_snap VALUES ('x')")
        con.execute("CREATE TABLE two_rows AS SELECT i::DOUBLE AS match_weight FROM range(2) t(i)")
        con.execute(
            "CREATE TABLE _fused_inc_edges_overlay AS "
            "SELECT 1.0::DOUBLE AS match_weight, 0.8::DOUBLE AS match_probability "
            "UNION ALL SELECT 2.0::DOUBLE AS match_weight, 0.9::DOUBLE AS match_probability"
        )
        with ProjectStore(":memory:") as store:
            store.initialize_layout("TelemEdge")
            with store.uow() as sess:
                sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
                sess.add(ModelVersion(version="v0002", kind="em", applied=False, threshold_weight=0.0, metrics_json={}))
            assert telem_mod._snapshot_baseline_drift_refs(con, store, "no_mw_snap", "v0001", seed=42) == 0

            dt_zero_ref, _ = telem_mod._compute_drift_telemetry(
                con, store, "missing_base", "v0001", n_base_records=10, n_curr_records=20
            )
            assert dt_zero_ref is not None
            assert dt_zero_ref["fitted"] is False

            with store.uow() as sess:
                mv1 = sess.get(ModelVersion, "v0001")
                assert mv1 is not None
                mv1.metrics_json = {
                    "drift_telemetry": {**dt_zero_ref, "fitted": True, "ref_train_count": 1, "n_base_records": 0}
                }
            dt_base0, _ = telem_mod._compute_drift_telemetry(
                con, store, "two_rows", "v0001", n_base_records=10, n_curr_records=20
            )
            assert dt_base0 is not None
            assert dt_base0["n_base_records"] == 10
            assert dt_base0["fitted"] is True

            with store.uow() as sess:
                mv2 = sess.get(ModelVersion, "v0002")
                assert mv2 is not None
                mv2.metrics_json = {"drift_telemetry": {**dt_zero_ref, "n_base_records": 1}}
            dt_base1, _ = telem_mod._compute_drift_telemetry(
                con, store, "missing_base", "v0002", n_base_records=10, n_curr_records=20
            )
            assert dt_base1 is not None
            assert dt_base1["n_base_records"] == 1
    finally:
        con.close()


def test_telemetry_ref_slice_none_negative_and_odd_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _read_drift_ref_slice negative count / None mp skip and _fetch_disjoint_drift_refs odd/1-row limits."""
    import duckdb

    from fused_engine.cluster.incremental_persist import telemetry as telem_mod
    from fused_engine.storage.store import ProjectStore

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE _fused_drift_ref_v0008 (idx BIGINT, mw DOUBLE, mp DOUBLE); "
            "INSERT INTO _fused_drift_ref_v0008 VALUES (0, 1.0, NULL), (1, 2.0, 0.5);"
        )
        no_attr = type("_NoAttr", (), {})()
        assert telem_mod._read_drift_ref_slice(con, no_attr, "v0008", start=0, count=-1) == []
        assert telem_mod._read_drift_ref_slice(con, no_attr, "v0008", start=0, count=2) == [[2.0, 0.5]]

        with ProjectStore(":memory:") as store:
            store.initialize_layout("TelemSlice")
            con.execute("CREATE TABLE four_ref AS SELECT i::DOUBLE AS match_weight FROM range(4) t(i)")
            _, ev3, ntr3, off3 = telem_mod._fetch_disjoint_drift_refs(
                con, store, "four_ref", "v0001", 3, seed=42, prev_state=None
            )
            assert (len(ev3), ntr3, off3) == (2, 2, 4)

            read_counts: list[int] = []
            orig_read = telem_mod._read_drift_ref_slice

            def _spy_read(c: Any, st: Any, mv: str, *, start: int, count: int) -> list[list[float]]:
                read_counts.append(count)
                return orig_read(c, st, mv, start=start, count=count)

            monkeypatch.setattr(telem_mod, "_read_drift_ref_slice", _spy_read)
            telem_mod._fetch_disjoint_drift_refs(con, store, "four_ref", "v0001", 1, seed=42, prev_state=None)
            assert read_counts[-1] == 0

            monkeypatch.setattr(telem_mod, "_snapshot_baseline_drift_refs", lambda *a, **kw: 1)
            rt_one, _, _, _ = telem_mod._fetch_disjoint_drift_refs(
                con, store, "four_ref", "v0001", 2, seed=42, prev_state=None
            )
            assert len(rt_one) == 1
    finally:
        con.close()


def test_hungarian_99_plus_1_split_has_zero_id_churn_for_untouched_members() -> None:
    members_99 = {f"r{i}" for i in range(99)}
    split_member = {"r99"}
    old_clusters = {"c_orig": members_99 | split_member}
    new_clusters_split_first = [split_member, members_99]
    new_clusters_kept_first = [members_99, split_member]

    matched_split_first = match_cluster_ids_hungarian(old_clusters, new_clusters_split_first)
    matched_kept_first = match_cluster_ids_hungarian(old_clusters, new_clusters_kept_first)

    assert matched_split_first == [None, "c_orig"]
    assert matched_kept_first == ["c_orig", None]


def test_hungarian_beats_greedy_on_global_maximum_overlap() -> None:
    old_clusters = {"c1": {f"a{i}" for i in range(10)}, "c2": {f"b{i}" for i in range(4)}}
    new_clusters = [{f"a{i}" for i in range(6)} | {f"b{i}" for i in range(4)}, {f"a{i}" for i in range(6, 10)}]

    matched = match_cluster_ids_hungarian(old_clusters, new_clusters)

    assert matched == ["c2", "c1"]


def test_hungarian_handles_empty_disjoint_and_merge_cases() -> None:
    old_merge = {"c_small": {"a", "b"}, "c_large": {"c", "d", "e"}}
    new_merged = [{"a", "b", "c", "d", "e"}]

    assert match_cluster_ids_hungarian({}, [{"a"}]) == [None]
    assert match_cluster_ids_hungarian({"c1": {"a"}}, []) == []
    assert match_cluster_ids_hungarian({"c1": {"a"}}, [{"z"}]) == [None]
    assert match_cluster_ids_hungarian(old_merge, new_merged) == ["c_large"]


def test_sequential_ec2st_null_safety_under_stationary_stream() -> None:
    rng = random.Random(101)
    ref = _sample_gamma_batch(rng, 400, drift=False)
    monitor = SequentialEC2STMonitor(
        ref,
        feature_names=("gamma_first_name", "gamma_surname", "gamma_dob", "gamma_postcode", "gamma_email"),
        alpha=0.05,
        seed=7,
    )

    steps = [monitor.update(_sample_gamma_batch(rng, 80, drift=False)) for _ in range(25)]

    assert monitor.alarmed is False
    assert all(not s.alarmed for s in steps)
    assert all(s.wealth > 0.0 for s in steps)
    assert max(s.wealth for s in steps) < monitor.alarm_threshold


def test_sequential_ec2st_detects_cancelled_sum_correlated_drift_and_root_cause() -> None:
    rng = random.Random(202)
    feature_names = ("gamma_first_name", "gamma_surname", "gamma_dob", "gamma_postcode", "gamma_email")
    ref = _sample_gamma_batch(rng, 500, drift=False)
    drifted_batches = [_sample_gamma_batch(rng, 80, drift=True) for _ in range(6)]
    ref_mean_sum = sum(sum(row) for row in ref) / len(ref)
    drift_flat = [row for batch in drifted_batches for row in batch]
    drift_mean_sum = sum(sum(row) for row in drift_flat) / len(drift_flat)
    monitor = SequentialEC2STMonitor(ref, feature_names=feature_names, alpha=0.05, seed=13)

    steps = [monitor.update(batch) for batch in drifted_batches]
    top_features = monitor.top_drift_features(k=2)

    assert abs(drift_mean_sum - ref_mean_sum) < 0.20
    assert monitor.alarmed is True
    assert steps[-1].wealth >= 20.0
    assert {name for name, _ in top_features} == {"gamma_first_name", "gamma_postcode"}


def test_sequential_ec2st_edge_cases_and_validation() -> None:
    ref_const = [[1.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    monitor = SequentialEC2STMonitor(ref_const, seed=5)

    noop = monitor.update([])
    first = monitor.update([[0.0, 1.0], [0.0, 0.0]])
    second = monitor.update([[0.0, 1.0], [0.0, 0.0]])

    assert noop.step == 0
    assert noop.wealth == 1.0
    assert first.step == 1
    assert second.step == 2
    assert math.isfinite(second.wealth)
    assert monitor.top_drift_features(k=0) == []

    with pytest.raises(ValueError, match="reference_vectors"):
        SequentialEC2STMonitor([])
    with pytest.raises(ValueError, match="alpha"):
        SequentialEC2STMonitor(ref_const, alpha=1.0)
    with pytest.raises(ValueError, match="alternatives"):
        SequentialEC2STMonitor(ref_const, alternatives=(0.4,))
    with pytest.raises(ValueError, match="feature_names"):
        SequentialEC2STMonitor(ref_const, feature_names=("only_one",))
    with pytest.raises(ValueError, match="dimension"):
        monitor.update([[1.0, 2.0, 3.0]])


def test_online_em_m_gated_tracks_gradual_drift_and_respects_eta_floor() -> None:
    m_hat = 0.90
    gradual_targets = [0.85, 0.80, 0.75, 0.70, 0.65]

    history: list[float] = [m_hat]
    updated_flags: list[bool] = []
    for step, obs in enumerate(gradual_targets):
        m_hat, updated = update_online_em_m_gated(m_hat, obs, step)
        history.append(m_hat)
        updated_flags.append(updated)
    m_floor, floor_updated = update_online_em_m_gated(0.80, 0.90, step=1000, eta_floor=0.10, alpha_decay=0.6)

    assert all(updated_flags)
    assert all(b < a for a, b in itertools.pairwise(history))
    assert 0.65 < m_hat < 0.73
    assert floor_updated is True
    assert m_floor == pytest.approx(0.81, abs=1e-9)


def test_online_em_m_gated_halts_on_sudden_schema_corruption_and_clamps_bounds() -> None:
    halted_m, halted_updated = update_online_em_m_gated(0.90, 0.10, step=0, shock_threshold=0.25)
    boundary_m, boundary_updated = update_online_em_m_gated(0.80, 0.55, step=0, shock_threshold=0.25)
    clamped_low, low_updated = update_online_em_m_gated(0.0, 0.0, step=0)
    clamped_high, high_updated = update_online_em_m_gated(1.0, 1.0, step=0)

    assert halted_updated is False
    assert halted_m == pytest.approx(0.90)
    assert boundary_updated is False
    assert boundary_m == pytest.approx(0.80)
    assert low_updated is True
    assert clamped_low == pytest.approx(1e-6)
    assert high_updated is True
    assert clamped_high == pytest.approx(1.0 - 1e-6)


def test_compute_prior_shift_bits() -> None:
    assert compute_prior_shift_bits(1000, 2000) == pytest.approx(-1.0)
    assert compute_prior_shift_bits(2000, 1000) == pytest.approx(1.0)
    assert compute_prior_shift_bits(500, 500) == pytest.approx(0.0)
    assert compute_prior_shift_bits(0, 1000) == 0.0
    assert compute_prior_shift_bits(1000, 0) == 0.0
    assert compute_prior_shift_bits(-5, 10) == 0.0


def test_ec2st_online_em_and_prior_shift_boundary_guards() -> None:
    """Verify EM and prior-shift boundary guards deterministically (always active under mutate profile)."""
    assert compute_prior_shift_bits(1, 4) == pytest.approx(-2.0)
    assert compute_prior_shift_bits(4, 1) == pytest.approx(2.0)
    assert compute_prior_shift_bits(0, 4) == 0.0
    assert compute_prior_shift_bits(4, 0) == 0.0

    m_neg, upd_neg = update_online_em_m_gated(0.8, 0.7, step=-5)
    assert upd_neg is True
    assert m_neg == pytest.approx(0.8 - (2.0**-0.6) * 0.1, abs=1e-5)
    m_halt, upd_halt = update_online_em_m_gated(0.8, 0.55, step=0)
    assert upd_halt is False
    assert m_halt == pytest.approx(0.8)


def _mc_telemetry_trial(trial: int, *, shifted: bool) -> bool:
    from fused_engine.cluster.incremental_persist import telemetry as telem_mod

    rng = random.Random((15000 if shifted else 9000) + trial)
    n_ref = 120 if shifted else 60
    ref_train = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(n_ref)]
    ref_eval_pool = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(n_ref)]
    if shifted:
        batch_h1 = sorted(
            ([rng.gauss(2.0, 1.0), rng.gauss(0.5, 0.2)] for _ in range(120)), key=lambda r: r[0], reverse=True
        )
        mon_h1, _ = telem_mod._run_drift_ec2st(ref_train, batch_h1, seed=trial, eval_ref_vecs=ref_eval_pool[:60])
        return mon_h1.alarmed
    prev_state: dict[str, object] | None = None
    log_w, off, alarmed = 0.0, 0, False
    for step_i in range(6):
        batch = sorted(
            ([rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(20)), key=lambda r: r[0], reverse=True
        )
        eval_need = 20 if prev_state is not None else 10
        eval_slice = ref_eval_pool[off : off + eval_need]
        off += len(eval_slice)
        mon_t, _ = telem_mod._run_drift_ec2st(
            ref_train, batch, seed=trial * 10 + step_i, prev_state=prev_state, eval_ref_vecs=eval_slice
        )
        log_w += mon_t.log_wealth
        alarmed = alarmed or (log_w >= -math.log(0.05) - 1e-12)
        prev_state = mon_t.export_state()
    return alarmed


def _mc_finite_pool_trial(trial: int) -> tuple[bool, float]:
    rng = random.Random(1000 + trial)
    ref = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(40)]
    mon = SequentialEC2STMonitor(ref, alpha=0.05, seed=2000 + trial)
    for _ in range(6):
        step_res = mon.update([[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(30)])
        assert 0.0 <= step_res.accuracy <= 1.0
        assert step_res.e_value > 0.0
    assert mon.pool_exhausted is True
    return mon.alarmed, mon.wealth


def test_sequential_ec2st_monte_carlo_ville_null_and_power() -> None:
    """Verify Ville's inequality (R=300) under finite pool exhaustion, len(ref)==1, and telemetry multi-batch/sorted H0 & H1."""
    trials = 300
    # (a) Stationary H0 with finite pool exhaustion: FA <= 0.05 + 3*SE (~0.088) and E[W_T] <= 1.15
    finite_res = [_mc_finite_pool_trial(t) for t in range(trials)]
    assert sum(1 for a, _ in finite_res if a) / trials <= 0.088
    assert sum(w for _, w in finite_res) / trials <= 1.15

    # (b) len(raw_ref) == 1 never reuses train as eval -> FA == 0.0
    for trial in range(trials):
        rng = random.Random(5000 + trial)
        mon1 = SequentialEC2STMonitor([[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)]], alpha=0.05, seed=trial)
        for _ in range(5):
            s = mon1.update([[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(20)])
            assert s.e_value == pytest.approx(1.0)
            assert s.accuracy == pytest.approx(0.5)
        assert mon1.alarmed is False

    # (c) telemetry._run_drift_ec2st multi-batch & sorted-batch under H0 (FA <= 0.088) and H1 (power >= 0.80)
    assert sum(1 for t in range(trials) if _mc_telemetry_trial(t, shifted=False)) / trials <= 0.088
    assert sum(1 for t in range(trials) if _mc_telemetry_trial(t, shifted=True)) / trials >= 0.80


def test_ec2st_math_primitives_sigmoid_moments_logistic_and_evalue() -> None:
    """Verify exact outputs for _sigmoid, _ref_moments, _logistic_step, and _binomial_e_value."""
    assert inc_mod._sigmoid(0.0) == pytest.approx(0.5)
    assert inc_mod._sigmoid(2.0) == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))
    assert inc_mod._sigmoid(-2.0) == pytest.approx(math.exp(-2.0) / (1.0 + math.exp(-2.0)))
    assert inc_mod._sigmoid(1000.0) == pytest.approx(1.0)
    assert inc_mod._sigmoid(-1000.0) == pytest.approx(0.0, abs=1e-12)

    means, scales = inc_mod._ref_moments([[0.0, 5.0], [4.0, 5.0]])
    assert means == pytest.approx([2.0, 5.0])
    assert scales == pytest.approx([2.0, 1.0])
    _, eps_scales = inc_mod._ref_moments([[0.0], [2e-6]])
    assert eps_scales == pytest.approx([1.0])

    samples = [([1.0, 0.0], 1.0), ([-1.0, 2.0], 0.0)]
    theta, bias, l2_reg, lr = [1.0, -0.5], 0.8, 0.2, 0.1
    p0 = inc_mod._sigmoid(0.8 + 1.0 * 1.0)
    p1 = inc_mod._sigmoid(0.8 + 1.0 * (-1.0) + (-0.5) * 2.0)
    err0, err1 = p0 - 1.0, p1 - 0.0
    exp_t0 = theta[0] - lr * ((err0 * 1.0 + err1 * (-1.0)) / 2.0 + l2_reg * theta[0])
    exp_t1 = theta[1] - lr * ((err0 * 0.0 + err1 * 2.0) / 2.0 + l2_reg * theta[1])
    exp_b = bias - lr * ((err0 + err1) / 2.0)
    got_t, got_b = inc_mod._logistic_step(samples, theta, bias, l2_reg, lr)
    assert got_t == pytest.approx([exp_t0, exp_t1])
    assert got_b == pytest.approx(exp_b)

    assert inc_mod._binomial_e_value(0, 0, (0.6,)) == pytest.approx(1.0)
    assert inc_mod._binomial_e_value(1, 1, (0.6,)) == pytest.approx(1.2)
    assert inc_mod._binomial_e_value(0, 1, (0.6,)) == pytest.approx(0.8)


def test_ec2st_split_disjointness_and_step1_defaults() -> None:
    mon1 = SequentialEC2STMonitor([[3.0, 4.0]], seed=1)
    assert len(mon1._ref_eval) == 0
    assert len(mon1._ref_train) == 1
    assert mon1.pool_exhausted is True
    assert mon1._means == pytest.approx([3.0, 4.0])
    assert mon1._scales == pytest.approx([1.0, 1.0])
    mon1.update([[10.0, 10.0]])
    s1_exhausted = mon1.update([[10.0, 10.0]])
    assert s1_exhausted.e_value == pytest.approx(1.0)
    assert s1_exhausted.accuracy == pytest.approx(0.5)
    assert s1_exhausted.alarmed is False

    mon2 = SequentialEC2STMonitor([[0.0, 10.0], [100.0, 200.0]], seed=1)
    assert len(mon2._ref_eval) == 1
    assert len(mon2._ref_train) == 1
    assert mon2._ref_eval != mon2._ref_train
    assert mon2._ref_train == [[0.0, 0.0]]

    ref10 = [[float(i), float(i * 2)] for i in range(10)]
    mon10 = SequentialEC2STMonitor(ref10, seed=7)
    assert len(mon10._ref_eval) == 5
    assert len(mon10._ref_train) == 5
    assert {tuple(r) for r in mon10._ref_eval}.isdisjoint({tuple(r) for r in mon10._ref_train})
    assert mon10._scales[0] > 1.0
    assert mon10._standardize([10.0, 20.0]) == pytest.approx(
        [(10.0 - mon10._means[0]) / mon10._scales[0], (20.0 - mon10._means[1]) / mon10._scales[1]]
    )

    s1 = mon10.update([[50.0, 100.0], [60.0, 120.0]])
    assert s1.step == 1
    assert s1.e_value == pytest.approx(1.0)
    assert s1.accuracy == pytest.approx(0.5)
    assert s1.wealth == pytest.approx(1.0)
    assert s1.alarmed is False


def test_ec2st_ties_resampling_boundaries_and_feature_ties() -> None:
    ref10 = [[float(i), float(i * 2)] for i in range(10)]
    mon_const = SequentialEC2STMonitor([[1.0, 1.0]] * 40, seed=11)
    mon_const.update([[1.0, 1.0]] * 20)
    s2_const = mon_const.update([[1.0, 1.0]] * 40)
    assert 0.2 < s2_const.accuracy < 0.8
    assert mon_const.pool_exhausted is True
    # Subsequent update after pool exhaustion emits neutral e_value=1.0 and acc=0.5 without mutating wealth
    prev_w = s2_const.wealth
    s3_const = mon_const.update([[100.0, 100.0]] * 10)
    assert s3_const.e_value == pytest.approx(1.0)
    assert s3_const.accuracy == pytest.approx(0.5)
    assert s3_const.wealth == pytest.approx(prev_w)

    mon_small = SequentialEC2STMonitor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], seed=3)
    assert len(mon_small._ref_eval) == 2
    for _ in range(8):
        sl = mon_small._sample_ref_slice([[0.0, 0.0], [1.0, 1.0]], 2)
        assert len({tuple(r) for r in sl}) == 2
    mon_small.update([[0.5, 0.5], [1.5, 1.5]])
    s_big = mon_small.update([[5.0, 5.0]] * 6)
    assert s_big.step == 2
    assert 0.0 <= s_big.accuracy <= 1.0
    assert s_big.e_value > 0.0

    mon_thr = SequentialEC2STMonitor([[0.0, 0.0]] * 10, alpha=2.0 / 3.0, alternatives=(0.75,), seed=1)
    mon_thr.update([[10.0, 10.0]] * 4)
    s_thr = mon_thr.update([[10.0, 10.0]])
    assert s_thr.wealth == pytest.approx(mon_thr.alarm_threshold)
    assert s_thr.alarmed is True

    with pytest.raises(ValueError, match="alpha"):
        SequentialEC2STMonitor(ref10, alpha=0.0)
    with pytest.raises(ValueError, match="alternatives"):
        SequentialEC2STMonitor(ref10, alternatives=(0.5,))
    with pytest.raises(ValueError, match="alternatives"):
        SequentialEC2STMonitor(ref10, alternatives=(1.0,))

    mon_tie = SequentialEC2STMonitor(
        [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]], feature_names=("z_feat", "a_feat", "m_feat"), seed=1
    )
    assert mon_tie.top_drift_features(k=2) == [("a_feat", 0.0), ("m_feat", 0.0)]


def test_log_wealth_survives_overflow_and_underflow_recovery() -> None:
    """Verify W3-S2-07: log_wealth avoids Inf * 0.0 = NaN poisoning and recovers from linear wealth == 0.0 underflow."""
    ref = [[0.0, 0.0]] * 100
    mon_over = SequentialEC2STMonitor(ref, alpha=0.05, alternatives=(0.75,), seed=7)
    for _ in range(30):
        mon_over.update([[10.0, 10.0]] * 80, fresh_reference_vectors=[[0.0, 0.0]] * 80)
    assert mon_over.log_wealth > 750.0
    # Opposing batch (classifier predicts + for +10, so -10 loses 100% of 1200 pairs -> linear e_val underflows to 0)
    s_opp = mon_over.update([[-10.0, -10.0]] * 1200, fresh_reference_vectors=[[0.0, 0.0]] * 1200)
    assert math.isfinite(mon_over.log_wealth)
    assert math.isfinite(s_opp.wealth)

    # Underflow recovery: 1200-loss batch drives linear wealth to 0.0, then strong drift recovers and triggers alarm!
    mon_under = SequentialEC2STMonitor(ref, alpha=0.05, alternatives=(0.75,), seed=7)
    mon_under.update([[10.0, 10.0]] * 20, fresh_reference_vectors=[[0.0, 0.0]] * 20)
    s_zero = mon_under.update([[-10.0, -10.0]] * 1200, fresh_reference_vectors=[[0.0, 0.0]] * 1200)
    assert s_zero.wealth == 0.0
    assert mon_under.log_wealth < -800.0
    assert mon_under.alarmed is False
    mon_under.update([[10.0, 10.0]] * 80, fresh_reference_vectors=[[0.0, 0.0]] * 80)
    for _ in range(30):
        mon_under.update([[10.0, 10.0]] * 80, fresh_reference_vectors=[[0.0, 0.0]] * 80)
    assert mon_under.log_wealth > math.log(20.0)
    assert mon_under.alarmed is True


def test_isfinite_and_non_bool_guards_across_stack_e() -> None:
    """Verify W3-S2-08: NaN, Inf, and bool inputs raise ValueError across SequentialEC2STMonitor, online EM, and Hungarian."""
    ref = [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.2, 0.8]]
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="m_hat"):
            update_online_em_m_gated(bad, 0.5, 0)
        with pytest.raises(ValueError, match="obs_rate"):
            update_online_em_m_gated(0.5, bad, 0)
        with pytest.raises(ValueError, match="shock_threshold"):
            update_online_em_m_gated(0.5, 0.5, 0, shock_threshold=bad)
        with pytest.raises(ValueError, match="eta_floor"):
            update_online_em_m_gated(0.5, 0.5, 0, eta_floor=bad)
        with pytest.raises(ValueError, match="alpha_decay"):
            update_online_em_m_gated(0.5, 0.5, 0, alpha_decay=bad)
        with pytest.raises(ValueError, match="reference_vectors"):
            SequentialEC2STMonitor([[bad, 1.0], [0.0, 1.0]])
        with pytest.raises(ValueError, match="l2_reg"):
            SequentialEC2STMonitor(ref, l2_reg=bad)

    with pytest.raises(ValueError, match="step"):
        update_online_em_m_gated(0.5, 0.5, True)
    with pytest.raises(ValueError, match="shock_threshold"):
        update_online_em_m_gated(0.5, 0.5, 0, shock_threshold=-0.1)
    with pytest.raises(ValueError, match="l2_reg"):
        SequentialEC2STMonitor(ref, l2_reg=-0.1)
    with pytest.raises(ValueError, match="seed"):
        SequentialEC2STMonitor(ref, seed=True)
    with pytest.raises(ValueError, match="n_base"):
        compute_prior_shift_bits(True, 10)
    with pytest.raises(ValueError, match="max_component_size"):
        match_cluster_ids_hungarian({"c1": {"a"}}, [{"a"}], max_component_size=1)

    mon = SequentialEC2STMonitor(ref, seed=1)
    with pytest.raises(ValueError, match="vector"):
        mon.update([[float("nan"), 0.0]])
    with pytest.raises(ValueError, match="k"):
        mon.top_drift_features(k=True)


def test_stack_e_inclusive_endpoints_and_component_size_boundary() -> None:
    """Verify inclusive parameter endpoints and exact max_component_size boundary across Stack E."""
    ref = [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.2, 0.8]]
    assert match_cluster_ids_hungarian({"c1": {"a"}}, [{"a"}], max_component_size=2) == ["c1"]
    mon_l2_zero = SequentialEC2STMonitor(ref, l2_reg=0.0, max_reference_size=2, seed=1)
    assert len(mon_l2_zero._ref_eval) == 1
    assert mon_l2_zero.update([[0.5, 0.5]]).step == 1
    m_sh0, u_sh0 = update_online_em_m_gated(0.5, 0.5, 0, shock_threshold=0.0)
    assert u_sh0 is False
    assert m_sh0 == pytest.approx(0.5)
    assert update_online_em_m_gated(0.5, 0.6, 0, eta_floor=0.0)[1] is True
    m_ef1, u_ef1 = update_online_em_m_gated(0.5, 0.6, 0, eta_floor=1.0)
    assert u_ef1 is True
    assert m_ef1 == pytest.approx(0.6)
    m_ad0, u_ad0 = update_online_em_m_gated(0.5, 0.6, 0, alpha_decay=0.0)
    assert u_ad0 is True
    assert m_ad0 == pytest.approx(0.6)
    assert match_cluster_ids_hungarian(
        {"c1": {f"a{i}" for i in range(10)}, "c2": {f"b{i}" for i in range(4)}},
        [{f"a{i}" for i in range(6)} | {f"b{i}" for i in range(4)}, {f"a{i}" for i in range(6, 10)}],
        max_component_size=4,
    ) == ["c2", "c1"]
    with pytest.raises(ValueError, match="reference_vectors"):
        inc_mod._ref_moments([[]])
    with pytest.raises(ValueError, match="reference_vectors"):
        SequentialEC2STMonitor([[]])


def test_component_hungarian_reservoir_cap_and_fresh_reference_vectors() -> None:
    """Verify W3-S3-01, W3-S3-04, and W3-S3-05: 1-edge fast path, greedy oversized fallback, reservoir cap, and fresh_reference_vectors."""
    # 500 disjoint 1-edge clusters + 1 oversized component hitting max_component_size=3 greedy fallback
    old_many = {f"c_{i:04d}": {f"m_{i}"} for i in range(500)}
    old_many["big_a"] = {"x1", "x2", "x3"}
    old_many["big_b"] = {"y1", "y2"}
    new_many = [{f"m_{i}"} for i in range(500)] + [{"x1", "x2", "y1"}, {"x3", "y2"}]
    matched = match_cluster_ids_hungarian(old_many, new_many, max_component_size=3)
    assert matched[:500] == [f"c_{i:04d}" for i in range(500)]
    assert matched[500:] == ["big_a", "big_b"]

    # Reservoir cap streams 300 generator items into 20 reference vectors deterministically
    mon_a = SequentialEC2STMonitor(([float(i), float(i % 5)] for i in range(300)), max_reference_size=20, seed=99)
    mon_b = SequentialEC2STMonitor(([float(i), float(i % 5)] for i in range(300)), max_reference_size=20, seed=99)
    assert len(mon_a._ref_eval) == 10
    assert len(mon_a._ref_train) == 10
    assert mon_a._ref_eval == mon_b._ref_eval
    with pytest.raises(ValueError, match="max_reference_size"):
        SequentialEC2STMonitor([[1.0, 2.0]], max_reference_size=1)

    # Disjoint cursor + fresh_reference_vectors on update()
    mon_f = SequentialEC2STMonitor([[0.0, 1.0], [1.0, 0.0]] * 10, seed=5)
    assert mon_f.update([], fresh_reference_vectors=[[0.0, 1.0]]).step == 0
    mon_f.update([[0.2, 0.8], [0.8, 0.2]], fresh_reference_vectors=[[0.1, 0.9], [0.9, 0.1]])
    assert mon_f._eval_cursor == 0  # fresh_reference_vectors leaves internal _ref_eval cursor untouched!
    s2 = mon_f.update([[0.2, 0.8], [0.8, 0.2]], fresh_reference_vectors=[[0.1, 0.9], [0.9, 0.1]])
    assert s2.step == 2
    assert mon_f._eval_cursor == 0
    with pytest.raises(ValueError, match="fresh_reference_vectors"):
        mon_f.update([[0.2, 0.8], [0.8, 0.2]], fresh_reference_vectors=[[0.1, 0.9]])


@st.composite
def _partition_pair_strategy(draw: st.DrawFn) -> tuple[dict[str, set[str]], list[set[str]], list[int]]:
    n_items = draw(st.integers(min_value=2, max_value=14))
    items = [f"u{i}" for i in range(n_items)]
    old_map: dict[str, set[str]] = {}
    for u in items:
        cid = f"old_{draw(st.integers(min_value=0, max_value=5))}"
        old_map.setdefault(cid, set()).add(u)
    new_map: dict[int, set[str]] = {}
    for u in items:
        nid = draw(st.integers(min_value=0, max_value=5))
        new_map.setdefault(nid, set()).add(u)
    new_list = list(new_map.values())
    perm = draw(st.permutations(list(range(len(new_list)))))
    return old_map, new_list, perm


@given(data=_partition_pair_strategy())
@settings(max_examples=capped_examples(40), deadline=None)
def test_property_hungarian_bijection_and_permutation_invariance(
    data: tuple[dict[str, set[str]], list[set[str]], list[int]],
) -> None:
    """Property (W3-S3-06): Hungarian matching is injective on assigned IDs, overlaps > 0, and is permutation-invariant."""
    old_clusters, new_clusters, perm = data
    assigned = match_cluster_ids_hungarian(old_clusters, new_clusters)
    non_none = [cid for cid in assigned if cid is not None]
    assert len(non_none) == len(set(non_none))
    for members, cid in zip(new_clusters, assigned, strict=True):
        if cid is not None:
            assert cid in old_clusters
            assert bool(members & old_clusters[cid])

    permuted_new = [new_clusters[i] for i in perm]
    assigned_perm = match_cluster_ids_hungarian(old_clusters, permuted_new)
    assert assigned_perm == [assigned[i] for i in perm]


@given(
    ref_vals=st.lists(
        st.tuples(
            st.floats(-5.0, 5.0, allow_nan=False, allow_infinity=False),
            st.floats(-5.0, 5.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=4,
        max_size=16,
    ),
    batch_vals=st.lists(
        st.tuples(
            st.floats(-5.0, 5.0, allow_nan=False, allow_infinity=False),
            st.floats(-5.0, 5.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=2,
        max_size=10,
    ),
    split_reference=st.booleans(),
    m_hat=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    obs_rate=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    step=st.integers(min_value=0, max_value=50),
)
@settings(max_examples=capped_examples(40), deadline=None)
def test_property_ec2st_and_online_em_invariants(
    ref_vals: list[tuple[float, float]],
    batch_vals: list[tuple[float, float]],
    split_reference: bool,
    m_hat: float,
    obs_rate: float,
    step: int,
) -> None:
    """Property (W3-S3-06): E-C2ST keeps finite wealth > 0 for both split_reference modes; online EM stays in [1e-6, 1 - 1e-6]."""
    ref_list = [list(r) for r in ref_vals]
    b_list = [list(r) for r in batch_vals]
    mon = SequentialEC2STMonitor(ref_list, seed=17, split_reference=split_reference)
    s1 = mon.update(b_list)
    if split_reference:
        steps_out = [s1, mon.update(b_list)]
    else:
        assert mon.pool_exhausted is True
        s2_exhausted = mon.update(b_list)
        assert s2_exhausted.e_value == 1.0
        fresh = [ref_list[i % len(ref_list)] for i in range(len(b_list))]
        steps_out = [s1, s2_exhausted, mon.update(b_list, fresh_reference_vectors=fresh)]
    for s in steps_out:
        assert math.isfinite(s.e_value)
        assert s.e_value > 0.0
        assert math.isfinite(s.wealth)
        assert s.wealth > 0.0
        assert 0.0 <= s.accuracy <= 1.0
    assert math.isfinite(mon.log_wealth)

    m_new, updated = update_online_em_m_gated(m_hat, obs_rate, step)
    assert math.isfinite(m_new)
    assert 1e-6 <= m_new <= 1.0 - 1e-6
    assert updated is (abs(obs_rate - m_hat) < 0.25)


def test_hungarian_deterministic_sorted_old_i_invariance() -> None:
    """Verify Hungarian matching is deterministic regardless of dict insertion order or tie ordering."""
    old_a = {"c_b": {"x1", "x2"}, "c_a": {"x3", "x4"}, "c_c": {"x5", "x6"}}
    old_b = {"c_c": {"x5", "x6"}, "c_a": {"x3", "x4"}, "c_b": {"x1", "x2"}}
    new_clusters = [{"x1", "x2", "x3", "x4"}, {"x5", "x6"}]

    res_a = match_cluster_ids_hungarian(old_a, new_clusters)
    res_b = match_cluster_ids_hungarian(old_b, new_clusters)
    assert res_a == res_b == ["c_a", "c_c"]


def test_classify_tombstone_events_merge_split_retire() -> None:
    from fused_engine.cluster.incremental_persist import classify_tombstone_events

    events = classify_tombstone_events(
        {"c_same": {"c_same"}, "c_merged": {"c_target"}, "c_split": {"c_split", "c_split_child"}, "c_retired": set()}
    )
    assert events == [
        ("c_merged", "c_target", "merge"),
        ("c_retired", None, "retire"),
        ("c_split", "c_split_child", "split"),
    ]


def test_drift_telemetry_persistence_short_batch_and_rollback() -> None:
    from fused_engine.cluster.incremental_persist import persist_incremental_results
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    with ProjectStore(":memory:") as store:
        store.initialize_layout("DriftUnit")
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
            con.execute(
                "CREATE TABLE _fused_inc_edges_overlay AS "
                "SELECT 'd' AS source_dataset_l, 'u1' AS unique_id_l, 'u1' AS qual_uid_l, 'd' AS source_dataset_r, 'u2' AS unique_id_r, 'u2' AS qual_uid_r, 4.0::DOUBLE AS match_weight, 0.94::DOUBLE AS match_probability "
                "UNION ALL SELECT 'd', 'u3', 'u3', 'd', 'u4', 'u4', 3.5::DOUBLE, 0.92::DOUBLE"
            )
            telem1: dict[str, object] = {}
            persist_incremental_results(
                con,
                store,
                [{"unique_id": "u1", "cluster_id": "c1"}],
                [],
                model_version="v0001",
                job_id="j1",
                telemetry_out=telem1,
            )
            dt1 = telem1["drift_telemetry"]
            assert isinstance(dt1, dict)
            assert dt1["steps"] == 1
            assert dt1["online_em_accepted"] is True

            # Second step with shock shift triggers shock-gated online EM; verify rollback restores step 1 telemetry
            con.execute(
                "CREATE OR REPLACE TABLE _fused_inc_edges_overlay AS "
                "SELECT 'd' AS source_dataset_l, 'u5' AS unique_id_l, 'u5' AS qual_uid_l, 'd' AS source_dataset_r, 'u6' AS unique_id_r, 'u6' AS qual_uid_r, -5.0::DOUBLE AS match_weight, 0.03::DOUBLE AS match_probability "
                "UNION ALL SELECT 'd', 'u7', 'u7', 'd', 'u8', 'u8', -6.0::DOUBLE, 0.02::DOUBLE "
                "UNION ALL SELECT 'd', 'u9', 'u9', 'd', 'u10', 'u10', -5.5::DOUBLE, 0.02::DOUBLE "
                "UNION ALL SELECT 'd', 'u11', 'u11', 'd', 'u12', 'u12', -4.5::DOUBLE, 0.04::DOUBLE"
            )

            def _boom() -> None:
                msg = "boom"
                raise RuntimeError(msg)

            with pytest.raises(RuntimeError, match="boom"):
                persist_incremental_results(
                    con,
                    store,
                    [{"unique_id": "u5", "cluster_id": "c2"}],
                    [],
                    model_version="v0001",
                    job_id="j_fail",
                    on_commit=_boom,
                )
            mv_after_rb = store.get_active_or_latest_model()
            assert mv_after_rb is not None
            assert isinstance(mv_after_rb.metrics_json, dict)
            assert mv_after_rb.metrics_json["drift_telemetry"]["steps"] == 1

            # Now commit step 2 cleanly and verify shock-gated online EM
            con.execute(
                "CREATE OR REPLACE TABLE _fused_inc_edges_overlay AS "
                "SELECT 'd' AS source_dataset_l, 'u5' AS unique_id_l, 'u5' AS qual_uid_l, 'd' AS source_dataset_r, 'u6' AS unique_id_r, 'u6' AS qual_uid_r, -5.0::DOUBLE AS match_weight, 0.03::DOUBLE AS match_probability "
                "UNION ALL SELECT 'd', 'u7', 'u7', 'd', 'u8', 'u8', -6.0::DOUBLE, 0.02::DOUBLE "
                "UNION ALL SELECT 'd', 'u9', 'u9', 'd', 'u10', 'u10', -5.5::DOUBLE, 0.02::DOUBLE "
                "UNION ALL SELECT 'd', 'u11', 'u11', 'd', 'u12', 'u12', -4.5::DOUBLE, 0.04::DOUBLE"
            )
            telem2: dict[str, object] = {}
            persist_incremental_results(
                con,
                store,
                [{"unique_id": "u5", "cluster_id": "c2"}],
                [],
                model_version="v0001",
                job_id="j2",
                telemetry_out=telem2,
            )
            dt2 = telem2["drift_telemetry"]
            assert isinstance(dt2, dict)
            assert dt2["steps"] == 2
            assert dt2["online_em_accepted"] is False
        finally:
            con.close()


def test_incremental_persisted_pair_id_matches_canonical_predict_hash(tmp_path: Path) -> None:
    """Verify F-071: incremental_persist computes canonical pair_id matching splink_layer.predict.canonical_pair_id_sql."""
    from fused_engine.cluster.incremental_persist import persist_incremental_results
    from fused_engine.splink_layer.predict import canonical_pair_id_sql, compute_pool_flip_rate
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    with ProjectStore(tmp_path / "f071_proj") as store:
        store.initialize_layout("F071")
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
            # Reversed (l, r) ordering, uppercase/prefixed sources, and empty single-source names
            con.execute(
                "CREATE TABLE _fused_inc_edges_overlay AS "
                "SELECT 'SRC_B' AS source_dataset_l, '2' AS unique_id_l, 'src_b:2' AS qual_uid_l, "
                "'norm_a' AS source_dataset_r, '1' AS unique_id_r, 'norm_a:1' AS qual_uid_r, 5.0::DOUBLE AS match_weight, 0.97::DOUBLE AS match_probability "
                "UNION ALL SELECT '', '9', '9', '', '3', '3', -2.0::DOUBLE, 0.2::DOUBLE"
            )
            persist_incremental_results(
                con, store, [{"unique_id": "src_b:2", "cluster_id": "c1"}], [], model_version="v0001", job_id="j_pid"
            )
            inc_pq = next(store.pairs_dir.glob("*/scored/v0001/incremental_edges.parquet"))
            inc_rows = con.execute(
                f"SELECT pair_id, match_weight FROM read_parquet('{inc_pq.as_posix()}') ORDER BY match_weight DESC"
            ).fetchall()
            ref_pq = tmp_path / "ref_pool.parquet"
            pid_sql = canonical_pair_id_sql("source_dataset_l", "unique_id_l", "source_dataset_r", "unique_id_r")
            con.execute(
                f"COPY (SELECT source_dataset_l, unique_id_l, source_dataset_r, unique_id_r, match_weight, {pid_sql} AS pair_id FROM ("
                "SELECT 'a' AS source_dataset_l, '1' AS unique_id_l, 'b' AS source_dataset_r, '2' AS unique_id_r, 5.0::DOUBLE AS match_weight "
                "UNION ALL SELECT 'default', '3', 'default', '9', 3.0::DOUBLE"
                f")) TO '{ref_pq.as_posix()}' (FORMAT PARQUET)"
            )
            ref_rows = con.execute(
                f"SELECT pair_id FROM read_parquet('{ref_pq.as_posix()}') ORDER BY match_weight DESC"
            ).fetchall()
            assert [int(r[0]) for r in inc_rows] == [int(r[0]) for r in ref_rows]
            flips, flip_rate = compute_pool_flip_rate(
                con, ref_pq, inc_pq, threshold_weight=0.0, prev_threshold_weight=0.0
            )
            assert flips == 1
            assert flip_rate == pytest.approx(0.5)
        finally:
            con.close()


def test_drift_telemetry_prior_shift_small_batch_ec2st_and_online_em_estimator() -> None:
    """Verify F-072: prior_shift_bits uses record counts, small batches avoid ref-vs-ref E-C2ST, and online_em_m_hat uses posterior-weighted match prob."""
    from fused_engine.cluster.incremental_persist import persist_incremental_results
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    with ProjectStore(":memory:") as store:
        store.initialize_layout("F072")
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            # 100 base records in clusters and 20 reference edges (10 matches p=0.95, 10 non-matches p=0.01)
            con.execute(
                "CREATE TABLE clusters AS SELECT ('c' || i)::VARCHAR AS cluster_id, ('u' || i)::VARCHAR AS unique_id FROM range(100) t(i)"
            )
            con.execute(
                "CREATE TABLE scored_pairs AS "
                "SELECT 'd' AS source_dataset_l, ('u' || i)::VARCHAR AS unique_id_l, 'd' AS source_dataset_r, ('u' || (i + 1))::VARCHAR AS unique_id_r, "
                "CASE WHEN i < 10 THEN 4.5::DOUBLE ELSE -5.0::DOUBLE END AS match_weight, "
                "CASE WHEN i < 10 THEN 0.95::DOUBLE ELSE 0.01::DOUBLE END AS match_probability "
                "FROM range(20) t(i)"
            )
            # 1) Add 100 new records with only 2 healthy-match + 18 non-match edges (raw rate p>=0.5 is 0.10, posterior-weighted ~0.87)
            con.execute(
                "CREATE TABLE _fused_inc_edges_overlay AS "
                "SELECT 'd' AS source_dataset_l, ('u' || (100 + i))::VARCHAR AS unique_id_l, ('u' || (100 + i))::VARCHAR AS qual_uid_l, "
                "'d' AS source_dataset_r, ('u' || (101 + i))::VARCHAR AS unique_id_r, ('u' || (101 + i))::VARCHAR AS qual_uid_r, "
                "CASE WHEN i < 2 THEN 4.5::DOUBLE ELSE -5.0::DOUBLE END AS match_weight, "
                "CASE WHEN i < 2 THEN 0.95::DOUBLE ELSE 0.01::DOUBLE END AS match_probability "
                "FROM range(20) t(i)"
            )
            telem_prior: dict[str, object] = {}
            new_100 = [{"unique_id": f"u{100 + i}", "cluster_id": f"c{100 + i}"} for i in range(100)]
            persist_incremental_results(
                con, store, new_100, [], model_version="v0001", job_id="j_f072_1", telemetry_out=telem_prior
            )
            dt1 = telem_prior["drift_telemetry"]
            assert isinstance(dt1, dict)
            # 100 -> 200 records => log2(100/200) = -1.0 bits (NOT edge counts)
            assert dt1["prior_shift_bits"] == pytest.approx(-1.0, abs=1e-3)
            # Posterior-weighted m_hat avoids false shock-gate under 90% non-match candidate dilution
            assert dt1["online_em_accepted"] is True
            assert float(dt1["online_em_m_hat"]) > 0.7

            # 2) Small shifted batch (size 2 < 4) against fresh high-weight reference model version detects shift
            with store.uow() as sess:
                sess.add(ModelVersion(version="v0002", kind="em", applied=False, threshold_weight=0.0, metrics_json={}))
                sess.add(ModelVersion(version="v0003", kind="em", applied=False, threshold_weight=0.0, metrics_json={}))
            con.execute(
                "CREATE OR REPLACE TABLE scored_pairs AS "
                "SELECT 'd' AS source_dataset_l, ('r' || i)::VARCHAR AS unique_id_l, 'd' AS source_dataset_r, ('s' || i)::VARCHAR AS unique_id_r, "
                "5.0::DOUBLE AS match_weight, 0.97::DOUBLE AS match_probability FROM range(20) t(i); "
                "CREATE OR REPLACE TABLE _fused_inc_edges_overlay AS "
                "SELECT 'd' AS source_dataset_l, 'sb1' AS unique_id_l, 'sb1' AS qual_uid_l, 'd' AS source_dataset_r, 'sb2' AS unique_id_r, 'sb2' AS qual_uid_r, -6.0::DOUBLE AS match_weight, 0.01::DOUBLE AS match_probability "
                "UNION ALL SELECT 'd', 'sb3', 'sb3', 'd', 'sb4', 'sb4', -6.5::DOUBLE, 0.01::DOUBLE"
            )
            telem_small: dict[str, object] = {}
            persist_incremental_results(
                con,
                store,
                [{"unique_id": "sb1", "cluster_id": "csb1"}],
                [],
                model_version="v0002",
                job_id="j_f072_2",
                telemetry_out=telem_small,
            )
            dt2 = telem_small["drift_telemetry"]
            assert isinstance(dt2, dict)
            assert float(dt2["e_value"]) > 1.0
            assert float(dt2["accuracy"]) == pytest.approx(1.0)
            assert dt2["ref_offset"] == 11

            # 3) Cold singleton batch (size 1) keeps neutral e_value=1.0 without destroying martingale wealth
            con.execute(
                "CREATE OR REPLACE TABLE _fused_inc_edges_overlay AS "
                "SELECT 'd' AS source_dataset_l, 'sb5' AS unique_id_l, 'sb5' AS qual_uid_l, 'd' AS source_dataset_r, 'sb6' AS unique_id_r, 'sb6' AS qual_uid_r, -6.0::DOUBLE AS match_weight, 0.01::DOUBLE AS match_probability"
            )
            telem_one: dict[str, object] = {}
            persist_incremental_results(
                con,
                store,
                [{"unique_id": "sb5", "cluster_id": "csb5"}],
                [],
                model_version="v0003",
                job_id="j_f072_3",
                telemetry_out=telem_one,
            )
            dt3 = telem_one["drift_telemetry"]
            assert isinstance(dt3, dict)
            assert float(dt3["e_value"]) == pytest.approx(1.0)
            assert float(dt3["log_wealth"]) == pytest.approx(0.0)
        finally:
            con.close()


def test_drift_telemetry_cumulative_prior_shift_obs_m_none_and_seed_determinism() -> None:
    """Verify cumulative prior shift (N_0 vs N_t), obs_m=None skipping online EM, and deterministic hash-ordered ref slices."""
    from fused_engine.cluster.incremental_persist import persist_incremental_results
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    with ProjectStore(":memory:") as store:
        store.initialize_layout("CumPrior")
        store.write_config({**store.read_config(), "seed": 77})
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters AS SELECT ('c' || i)::VARCHAR AS cluster_id, ('u' || i)::VARCHAR AS unique_id FROM range(100) t(i); "
                "CREATE TABLE scored_pairs AS SELECT 'd' AS source_dataset_l, ('u' || i)::VARCHAR AS unique_id_l, "
                "'d' AS source_dataset_r, ('u' || (i + 1))::VARCHAR AS unique_id_r, 4.0::DOUBLE AS match_weight, 0.92::DOUBLE AS match_probability FROM range(20) t(i); "
                "CREATE TABLE _fused_inc_edges_overlay AS SELECT 'd' AS source_dataset_l, ('n' || i)::VARCHAR AS unique_id_l, ('n' || i)::VARCHAR AS qual_uid_l, "
                "'d' AS source_dataset_r, ('m' || i)::VARCHAR AS unique_id_r, ('m' || i)::VARCHAR AS qual_uid_r, 4.0::DOUBLE AS match_weight, 0.92::DOUBLE AS match_probability FROM range(10) t(i)"
            )
            t1: dict[str, object] = {}
            persist_incremental_results(
                con,
                store,
                [{"unique_id": f"u{100 + i}", "cluster_id": f"c{100 + i}"} for i in range(100)],
                [],
                model_version="v0001",
                job_id="j_cum1",
                telemetry_out=t1,
            )
            dt1 = t1["drift_telemetry"]
            assert isinstance(dt1, dict)
            assert dt1["prior_shift_bits"] == pytest.approx(-1.0, abs=1e-3)
            assert dt1["n_base_records"] == 100

            con.execute(
                "CREATE OR REPLACE TABLE _fused_inc_edges_overlay AS "
                "SELECT 'd' AS source_dataset_l, 'z1' AS unique_id_l, 'z1' AS qual_uid_l, 'd' AS source_dataset_r, 'z2' AS unique_id_r, 'z2' AS qual_uid_r, -50.0::DOUBLE AS match_weight, 0.0::DOUBLE AS match_probability"
            )
            t2: dict[str, object] = {}
            persist_incremental_results(
                con,
                store,
                [{"unique_id": f"u{200 + i}", "cluster_id": f"c{200 + i}"} for i in range(200)],
                [],
                model_version="v0001",
                job_id="j_cum2",
                telemetry_out=t2,
            )
            dt2 = t2["drift_telemetry"]
            assert isinstance(dt2, dict)
            assert dt2["prior_shift_bits"] == pytest.approx(-2.0, abs=1e-3)
            assert dt2["n_base_records"] == 100
            assert dt2["online_em_accepted"] is False
            assert float(dt2["online_em_m_hat"]) == pytest.approx(float(dt1["online_em_m_hat"]))
        finally:
            con.close()


def test_ec2st_restore_state_restandardizes_ref_train_and_eval() -> None:
    """Verify #58 #2: restore_state recomputes _ref_train and _ref_eval under restored (means, scales)."""
    mon_a = SequentialEC2STMonitor([[0.0, 0.0], [2.0, 2.0]], split_reference=False, seed=1)
    mon_b = SequentialEC2STMonitor([[100.0, 100.0], [102.0, 102.0]], split_reference=False, seed=1)
    mon_b.restore_state(mon_a.export_state())
    assert mon_b._means == pytest.approx([1.0, 1.0])
    assert mon_b._scales == pytest.approx([1.0, 1.0])
    assert [pytest.approx(r) for r in [[99.0, 99.0], [101.0, 101.0]]] == mon_b._ref_train

    mon_c = SequentialEC2STMonitor([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0], [6.0, 6.0]], split_reference=True, seed=7)
    raw_eval = list(mon_c._raw_ref_eval)
    mon_c.restore_state(mon_a.export_state())
    assert [pytest.approx([r[0] - 1.0, r[1] - 1.0]) for r in raw_eval] == mon_c._ref_eval


def test_drift_telemetry_immutable_baseline_snapshot_disk(tmp_path: Path) -> None:
    """Verify #58 #1 (disk Parquet): multi-batch persist snapshots baseline once, avoids contamination/reuse, exhausts finitely, and cleans up on rollback."""
    from fused_engine.cluster.incremental_persist import persist_incremental_results
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    with ProjectStore(tmp_path / "drift_snap_disk") as store:
        store.initialize_layout("DriftSnapDisk")
        store.write_config({**store.read_config(), "seed": 42})
        with store.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store.get_duckdb_cursor()
        try:
            store.write_parquet_atomic(
                "SELECT 'c0'::VARCHAR AS cluster_id, 'b0'::VARCHAR AS unique_id",
                store.cache_dir / "clusters_v0001.parquet",
                con=con,
                mount_view_as="clusters",
            )
            # Real disk-backed Parquet scored_pairs: 40 baseline edges with mw in [-0.4, 0.4]
            scored_dir = store.pairs_dir / "0123456789abcdef" / "scored" / "v0001"
            scored_dir.mkdir(parents=True, exist_ok=True)
            base_pq = scored_dir / "scored_part_0.parquet"
            con.execute(
                f"COPY (SELECT 'd' AS source_dataset_l, ('b' || i)::VARCHAR AS unique_id_l, "
                f"'d' AS source_dataset_r, ('c' || i)::VARCHAR AS unique_id_r, "
                f"((i % 5) - 2) * 0.2::DOUBLE AS match_weight, 0.5::DOUBLE AS match_probability FROM range(40) t(i)) "
                f"TO '{base_pq.as_posix()}' (FORMAT PARQUET)"
            )
            store.hydrate_views(con=con)
            # Step 0 rollback deletes newly created drift_ref_v0001.parquet
            con.execute(
                "CREATE TABLE _fused_inc_edges_overlay AS SELECT 'd' AS source_dataset_l, ('rb' || i)::VARCHAR AS unique_id_l, ('rb' || i)::VARCHAR AS qual_uid_l, "
                "'d' AS source_dataset_r, ('rc' || i)::VARCHAR AS unique_id_r, ('rc' || i)::VARCHAR AS qual_uid_r, 50.0::DOUBLE AS match_weight, 0.99::DOUBLE AS match_probability FROM range(10) t(i)"
            )

            def _fail() -> None:
                msg = "rollback_snap"
                raise RuntimeError(msg)

            with pytest.raises(RuntimeError, match="rollback_snap"):
                persist_incremental_results(
                    con,
                    store,
                    [{"unique_id": "rb0", "cluster_id": "cr0"}],
                    [],
                    model_version="v0001",
                    job_id="j_rb",
                    on_commit=_fail,
                )
            snap_pq = store.cache_dir / "drift_ref_v0001.parquet"
            assert not snap_pq.exists()

            # 5 sequential batches of 10 heavily shifted edges (+50.0) appended to scored_pairs
            prev_wealth: float | None = None
            for step_i in range(5):
                con.execute(
                    f"CREATE OR REPLACE TABLE _fused_inc_edges_overlay AS SELECT 'd' AS source_dataset_l, ('n{step_i}_' || i)::VARCHAR AS unique_id_l, ('n{step_i}_' || i)::VARCHAR AS qual_uid_l, "
                    f"'d' AS source_dataset_r, ('m{step_i}_' || i)::VARCHAR AS unique_id_r, ('m{step_i}_' || i)::VARCHAR AS qual_uid_r, 50.0::DOUBLE AS match_weight, 0.99::DOUBLE AS match_probability FROM range(10) t(i)"
                )
                telem: dict[str, object] = {}
                persist_incremental_results(
                    con,
                    store,
                    [{"unique_id": f"n{step_i}_0", "cluster_id": f"cn{step_i}"}],
                    [],
                    model_version="v0001",
                    job_id=f"j_disk_{step_i}",
                    telemetry_out=telem,
                )
                assert snap_pq.is_file()
                # Snapshot stays immutable at 40 baseline rows (zero +50.0 batch contamination)
                snap_rows = con.execute(f"SELECT mw FROM read_parquet('{snap_pq.as_posix()}')").fetchall()
                assert len(snap_rows) == 40
                assert all(abs(float(r[0])) <= 1.0 for r in snap_rows)
                dt = telem["drift_telemetry"]
                assert isinstance(dt, dict)
                if step_i >= 3:
                    # 40 baseline -> n_train=20, eval pool=20; step 0 uses 5, step 1 uses 10, step 2 uses 5 -> exhausted at step 3+!
                    assert float(dt["e_value"]) == pytest.approx(1.0)
                    assert float(dt["accuracy"]) == pytest.approx(0.5)
                    assert dt["ref_offset"] == 40
                    assert prev_wealth is not None
                    assert float(dt["wealth"]) == pytest.approx(prev_wealth)
                prev_wealth = float(dt["wealth"])
            assert con.execute("SELECT COUNT(*) FROM duckdb_external_file_cache()").fetchone() == (0,)
        finally:
            con.close()


def test_drift_telemetry_immutable_baseline_snapshot_inmem() -> None:
    """Verify #58 #1 (in-memory): _fused_drift_ref_v0001 stays immutable across batches, exhausts finitely, and drops on rollback."""
    from fused_engine import sqlutil as su
    from fused_engine.cluster.incremental_persist import persist_incremental_results
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    with ProjectStore(":memory:") as store_mem:
        store_mem.initialize_layout("DriftSnapMem")
        with store_mem.uow() as sess:
            sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
        con = store_mem.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); "
                "CREATE TABLE scored_pairs AS SELECT 'd' AS source_dataset_l, ('b' || i)::VARCHAR AS unique_id_l, "
                "'d' AS source_dataset_r, ('c' || i)::VARCHAR AS unique_id_r, 0.0::DOUBLE AS match_weight, 0.5::DOUBLE AS match_probability FROM range(12) t(i); "
                "CREATE TABLE _fused_inc_edges_overlay AS SELECT 'd' AS source_dataset_l, ('x' || i)::VARCHAR AS unique_id_l, ('x' || i)::VARCHAR AS qual_uid_l, "
                "'d' AS source_dataset_r, ('y' || i)::VARCHAR AS unique_id_r, ('y' || i)::VARCHAR AS qual_uid_r, 25.0::DOUBLE AS match_weight, 0.99::DOUBLE AS match_probability FROM range(8) t(i)"
            )
            with pytest.raises(RuntimeError, match="mem_rb"):
                persist_incremental_results(
                    con,
                    store_mem,
                    [{"unique_id": "x0", "cluster_id": "cx0"}],
                    [],
                    model_version="v0001",
                    job_id="j_mem_rb",
                    on_commit=lambda: (_ for _ in ()).throw(RuntimeError("mem_rb")),
                )
            assert not su.table_exists(con, "_fused_drift_ref_v0001")

            # Reset clean 12-row baseline scored_pairs and run 3 sequential batches
            con.execute(
                "CREATE OR REPLACE TABLE scored_pairs AS SELECT 'd' AS source_dataset_l, ('b' || i)::VARCHAR AS unique_id_l, "
                "'d' AS source_dataset_r, ('c' || i)::VARCHAR AS unique_id_r, 0.0::DOUBLE AS match_weight, 0.5::DOUBLE AS match_probability FROM range(12) t(i)"
            )
            for step_i in range(3):
                con.execute(
                    f"CREATE OR REPLACE TABLE _fused_inc_edges_overlay AS SELECT 'd' AS source_dataset_l, ('x{step_i}_' || i)::VARCHAR AS unique_id_l, ('x{step_i}_' || i)::VARCHAR AS qual_uid_l, "
                    f"'d' AS source_dataset_r, ('y{step_i}_' || i)::VARCHAR AS unique_id_r, ('y{step_i}_' || i)::VARCHAR AS qual_uid_r, 25.0::DOUBLE AS match_weight, 0.99::DOUBLE AS match_probability FROM range(8) t(i)"
                )
                telem_m: dict[str, object] = {}
                persist_incremental_results(
                    con,
                    store_mem,
                    [{"unique_id": f"x{step_i}_0", "cluster_id": f"cm{step_i}"}],
                    [],
                    model_version="v0001",
                    job_id=f"j_mem_{step_i}",
                    telemetry_out=telem_m,
                )
                dtm = telem_m["drift_telemetry"]
                assert isinstance(dtm, dict)
                if step_i == 2:
                    assert float(dtm["e_value"]) == pytest.approx(1.0)
                    assert float(dtm["accuracy"]) == pytest.approx(0.5)
                    assert dtm["ref_offset"] == 12
            snap_m = con.execute("SELECT mw FROM _fused_drift_ref_v0001").fetchall()
            assert len(snap_m) == 12
            assert all(float(r[0]) == 0.0 for r in snap_m)
        finally:
            con.close()


def test_pr43_10_vertex_disjoint_drift_supermartingale_null_validity() -> None:
    """PR43-10: Vertex-disjoint edge matching restores i.i.d. supermartingale validity under correlated graph edges."""
    import duckdb
    import pyarrow as pa

    from fused_engine.cluster.incremental_persist import telemetry as telem_mod

    con = duckdb.connect(":memory:")
    try:
        es: list[float] = []
        alarms = 0
        trials = 120
        for t in range(trials):
            rng = random.Random(3000 + t)
            for tbl, n_nodes in (("sp_ref", 80), ("ov_b1", 30), ("ov_b2", 30)):
                z = [rng.gauss(0.0, 1.0) for _ in range(n_nodes)]
                uid_l: list[str] = []
                uid_r: list[str] = []
                mw: list[float] = []
                mp: list[float] = []
                for i in range(n_nodes):
                    for j in range(i + 1, min(n_nodes, i + 7)):
                        w = z[i] + z[j] + rng.gauss(0.0, 0.5)
                        uid_l.append(f"u{i}")
                        uid_r.append(f"u{j}")
                        mw.append(w)
                        mp.append(1.0 / (1.0 + math.pow(2.0, -w)))
                arrow_tbl = pa.table(
                    {
                        "unique_id_l": pa.array(uid_l, type=pa.string()),
                        "unique_id_r": pa.array(uid_r, type=pa.string()),
                        "match_weight": pa.array(mw, type=pa.float64()),
                        "match_probability": pa.array(mp, type=pa.float64()),
                    }
                )
                con.register(tbl, arrow_tbl)
            ref_v = telem_mod._fetch_edge_drift_vectors(con, "sp_ref", seed=t)
            b1_v = telem_mod._fetch_edge_drift_vectors(con, "ov_b1", seed=t)
            b2_v = telem_mod._fetch_edge_drift_vectors(con, "ov_b2", seed=t)
            assert len(ref_v) <= 40
            mon = SequentialEC2STMonitor(ref_v, alpha=0.05, seed=t)
            mon.update(b1_v)
            s2 = mon.update(b2_v)
            es.append(s2.e_value)
            alarms += int(s2.alarmed)
        assert sum(es) / trials <= 1.25
        assert alarms / trials <= 0.088
    finally:
        con.close()


def test_pr43_11_aligned_truncation_support_null_h0() -> None:
    """PR43-11: Identical H0 N(0,3) distributions with aligned min_match_weight yield alarmed=False and E[E_t] <= 1."""
    import duckdb
    import pyarrow as pa

    from fused_engine.cluster.incremental_persist import telemetry as telem_mod
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    con = duckdb.connect(":memory:")
    try:
        es: list[float] = []
        alarms = 0
        trials = 40
        for t in range(trials):
            rng = random.Random(7000 + t)
            ref_ws = [(i, w) for i in range(600) if (w := rng.gauss(0.0, 3.0)) >= -8.0]
            ov_ws = [(i, w) for i in range(400) if (w := rng.gauss(0.0, 3.0)) >= 0.0]
            con.register(
                "sp_h0",
                pa.table(
                    {
                        "source_dataset_l": pa.array(["d"] * len(ref_ws), type=pa.string()),
                        "unique_id_l": pa.array([f"r{i}" for i, _ in ref_ws], type=pa.string()),
                        "source_dataset_r": pa.array(["d"] * len(ref_ws), type=pa.string()),
                        "unique_id_r": pa.array([f"s{i}" for i, _ in ref_ws], type=pa.string()),
                        "match_weight": pa.array([w for _, w in ref_ws], type=pa.float64()),
                        "match_probability": pa.array(
                            [1.0 / (1.0 + math.pow(2.0, -w)) for _, w in ref_ws], type=pa.float64()
                        ),
                    }
                ),
            )
            con.register(
                "_fused_inc_edges_overlay",
                pa.table(
                    {
                        "source_dataset_l": pa.array(["d"] * len(ov_ws), type=pa.string()),
                        "unique_id_l": pa.array([f"n{i}" for i, _ in ov_ws], type=pa.string()),
                        "qual_uid_l": pa.array([f"n{i}" for i, _ in ov_ws], type=pa.string()),
                        "source_dataset_r": pa.array(["d"] * len(ov_ws), type=pa.string()),
                        "unique_id_r": pa.array([f"m{i}" for i, _ in ov_ws], type=pa.string()),
                        "qual_uid_r": pa.array([f"m{i}" for i, _ in ov_ws], type=pa.string()),
                        "match_weight": pa.array([w for _, w in ov_ws], type=pa.float64()),
                        "match_probability": pa.array(
                            [1.0 / (1.0 + math.pow(2.0, -w)) for _, w in ov_ws], type=pa.float64()
                        ),
                    }
                ),
            )
            with ProjectStore(":memory:") as store:
                store.initialize_layout(f"H0_{t}")
                with store.uow() as sess:
                    sess.add(
                        ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={})
                    )
                dt, _ = telem_mod._compute_drift_telemetry(
                    con, store, "sp_h0", "v0001", seed=t, min_match_weight=0.0, threshold_weight=0.0
                )
                assert dt is not None
                es.append(float(dt["e_value"]))
                alarms += int(bool(dt["alarmed"]))
        assert sum(es) / trials <= 1.35
        assert alarms / trials <= 0.10
    finally:
        con.close()


@given(scale_exp=st.integers(min_value=120, max_value=250), sign=st.sampled_from((-1.0, 1.0)))
@settings(max_examples=capped_examples(20), deadline=None)
def test_pr43_23_extreme_zero_std_features_stay_finite(scale_exp: int, sign: float) -> None:
    """PR43-23: Extreme 1e160+ features with std==0 reference never raise ValueError: z must be finite."""
    huge = sign * (10.0**scale_exp)
    mon = SequentialEC2STMonitor([[0.0, 0.0]] * 12, seed=7)
    s1 = mon.update([[huge, 0.0]] * 4)
    s2 = mon.update([[huge, 0.0]] * 4)
    for s in (s1, s2):
        assert math.isfinite(s.e_value)
        assert math.isfinite(s.wealth)
    assert math.isfinite(mon.log_wealth)
    mon_huge_ref = SequentialEC2STMonitor([[huge, 0.0]] * 12, seed=7)
    s3 = mon_huge_ref.update([[0.0, 0.0]] * 4)
    assert math.isfinite(s3.wealth)


def test_pr43_118_logistic_l2_lipschitz_stability_large_reg() -> None:
    """PR43-118: High l2_reg (4.0, 1e12) converges stably without sign inversion or ValueError."""
    rng = random.Random(42)
    ref = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(400)]
    mon_reg4 = SequentialEC2STMonitor(ref, l2_reg=4.0, alpha=0.05, seed=7)
    for _ in range(4):
        mon_reg4.update([[rng.gauss(3.5, 1.0), rng.gauss(0.0, 1.0)] for _ in range(40)])
    assert mon_reg4.theta[0] > 0.0
    assert mon_reg4.alarmed is True

    mon_huge_reg = SequentialEC2STMonitor(ref, l2_reg=1e12, alpha=0.05, seed=7)
    s1 = mon_huge_reg.update([[rng.gauss(3.5, 1.0), rng.gauss(0.0, 1.0)] for _ in range(40)])
    s2 = mon_huge_reg.update([[rng.gauss(3.5, 1.0), rng.gauss(0.0, 1.0)] for _ in range(40)])
    assert math.isfinite(s1.wealth)
    assert math.isfinite(s2.wealth)
    assert mon_huge_reg.theta[0] >= 0.0


def test_pr43_43_online_em_estep_robbins_monro_and_abrupt_drift() -> None:
    """PR43-43: True E-step agreement prob, Robbins-Monro eta_floor=0.0, and abrupt drift adaptation."""
    from fused_engine.cluster.incremental_persist import telemetry as telem_mod

    # (a) True E-step P(w >= 0 | M) vs biased sum(p^2)/sum(p)
    vecs = [[2.0, 0.6], [2.0, 0.6], [-2.0, 0.2]]
    assert telem_mod._posterior_weighted_match_prob(vecs) == pytest.approx(1.2 / 1.4)

    # (b) Default eta_floor=0.0 satisfies Robbins-Monro vanishing step size
    m_late, ok_late = update_online_em_m_gated(0.80, 0.90, step=10_000)
    assert ok_late is True
    assert m_late - 0.80 < 0.001

    # (c) Sustained abrupt drift (0.90 -> 0.50) rejects transient glitches then adapts (not 0/100 lockout)
    m_hat = 0.90
    streak = 0
    accepted_count = 0
    for step in range(20):
        m_hat, ok = update_online_em_m_gated(m_hat, 0.50, step, consecutive_shocks=streak)
        if ok:
            accepted_count += 1
            streak = 0
        else:
            streak += 1
    assert accepted_count >= 15
    assert m_hat < 0.65


def test_pr43_48_pool_exhausted_schema_and_no_self_train() -> None:
    """PR43-48: Telemetry & DriftTelemetrySummary surface pool_exhausted; empty ref_vecs never self-trains on batch."""
    import duckdb

    from fused_engine.cluster.incremental_persist import telemetry as telem_mod
    from fused_engine.schemas.clusters_outputs import DriftTelemetrySummary
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    prev_s = {"fitted": True, "theta": [1.5, -0.5], "bias": 0.25, "means": [0.0, 0.5], "scales": [1.0, 1.0]}
    mon, step_res = telem_mod._run_drift_ec2st(
        [], [[10.0, 0.99], [11.0, 0.99]], prev_state=prev_s, eval_ref_vecs=[[-10.0, 0.01], [-11.0, 0.01]]
    )
    assert mon.theta == pytest.approx([1.5, -0.5])
    assert mon.bias == pytest.approx(0.25)
    assert step_res.e_value > 1.0

    con = duckdb.connect(":memory:")
    try:
        with ProjectStore(":memory:") as store:
            store.initialize_layout("PoolExh")
            with store.uow() as sess:
                sess.add(ModelVersion(version="v0001", kind="em", applied=True, threshold_weight=0.0, metrics_json={}))
            con.execute(
                "CREATE TABLE scored_pairs AS SELECT 'd' AS source_dataset_l, ('r' || i)::VARCHAR AS unique_id_l, "
                "'d' AS source_dataset_r, ('s' || i)::VARCHAR AS unique_id_r, 0.0::DOUBLE AS match_weight, 0.5::DOUBLE AS match_probability FROM range(6) t(i); "
                "CREATE TABLE _fused_inc_edges_overlay AS SELECT 'd' AS source_dataset_l, ('n' || i)::VARCHAR AS unique_id_l, ('n' || i)::VARCHAR AS qual_uid_l, "
                "'d' AS source_dataset_r, ('m' || i)::VARCHAR AS unique_id_r, ('m' || i)::VARCHAR AS qual_uid_r, 10.0::DOUBLE AS match_weight, 0.99::DOUBLE AS match_probability FROM range(6) t(i);"
            )
            dt, _ = telem_mod._compute_drift_telemetry(con, store, "scored_pairs", "v0001", seed=42)
            assert dt is not None
            assert dt["pool_exhausted"] is True
            summary = DriftTelemetrySummary.model_validate(
                {k: v for k, v in dt.items() if k in DriftTelemetrySummary.model_fields}
            )
            assert summary.pool_exhausted is True
    finally:
        con.close()


def test_pr43_75_prior_shift_bits_link_only_and_non_tiny_lambda() -> None:
    """PR43-75: Exact Fellegi-Sunter prior shift bits for 2-source link_only and non-tiny prior match prob."""
    # 2-source link_only: (100, 100) -> (100, 200) halves prior lambda => exactly -1.0000 bits (not -0.5850)
    assert compute_prior_shift_bits(100, 100, link_only=True, n_base_other=100, n_curr_other=200) == pytest.approx(
        -1.0, abs=1e-6
    )
    # Non-tiny lambda=0.20 doubling N 100 -> 200 => lambda 0.20 -> 0.10 => log2(4/9) = -1.169925 bits
    assert compute_prior_shift_bits(100, 200, prior_match_prob=0.20) == pytest.approx(math.log2(4.0 / 9.0), abs=1e-6)
    with pytest.raises(ValueError, match="prior_match_prob"):
        compute_prior_shift_bits(100, 200, prior_match_prob=1.0)


def test_incremental_common_weight_and_prefix_helpers() -> None:
    """Cover incremental_common _finite_match_weight, _match_weight_to_prob, _strip_src_pfx, and _lower_pfx."""
    from fused_engine.cluster import incremental_common as ic_mod

    class _BadFloatInt(int):
        def __float__(self) -> float:
            raise TypeError("bad_float")

    assert ic_mod._finite_match_weight(None) is None
    assert ic_mod._finite_match_weight(True) is None
    assert ic_mod._finite_match_weight(object()) is None
    assert ic_mod._finite_match_weight("not_a_float") is None
    assert ic_mod._finite_match_weight(_BadFloatInt(1)) is None
    assert ic_mod._finite_match_weight(float("inf")) is None
    assert ic_mod._finite_match_weight("2.5") == 2.5

    assert ic_mod._match_weight_to_prob(0.5) == 1.0 / (1.0 + math.pow(2.0, -0.5))
    assert ic_mod._match_weight_to_prob(-2.0) == pytest.approx(0.2)
    assert ic_mod._match_weight_to_prob(-1024.0) == 0.0
    assert ic_mod._match_weight_to_prob(-1025.0) == 0.0
    assert ic_mod._match_weight_to_prob(-1023.0) > 0.0
    assert ic_mod._match_weight_to_prob(1075.0) == 1.0
    with pytest.raises(ValueError, match="finite"):
        ic_mod._match_weight_to_prob(float("nan"))

    assert ic_mod._strip_src_pfx("NORM_a") == "a"
    assert ic_mod._strip_src_pfx("norma") == "norma"
    assert ic_mod._strip_src_pfx("norm__") == "_"
    assert ic_mod._strip_src_pfx("SRC_b") == "b"

    assert ic_mod._lower_pfx("A:1") == "a:1"
    assert ic_mod._lower_pfx(uid="A:1", is_ms=True) == "a:1"
    assert ic_mod._lower_pfx("Foo:1", is_ms=False) == "Foo:1"
    assert ic_mod._lower_pfx("SRC_X:1", is_ms=False) == "x:1"
    assert ic_mod._lower_pfx("NORM_A:1", is_ms=False) == "a:1"
    cmap_a = {"a_other": "Z", "SrcA": "CanonA"}
    assert ic_mod._lower_pfx("SRCA:1", is_ms=False, source_canon_map=cmap_a) == "canona:1"
    assert ic_mod._lower_pfx("SRCB:1", is_ms=False, source_canon_map={"srcb": "CanonB"}) == "canonb:1"
    cmap_b = {"alias_b": "MidB"}
    assert ic_mod._lower_pfx("MIDB:1", is_ms=False, source_canon_map=cmap_b) == "midb:1"
    assert ic_mod._lower_pfx("AAA:1", is_ms=False, source_canon_map=cmap_b) == "AAA:1"
    assert ic_mod._lower_pfx("ZZZ:1", is_ms=False, source_canon_map=cmap_b) == "ZZZ:1"


def test_incremental_common_sql_and_config_helpers() -> None:
    """Cover _normalize_uid_col_sql, _qualify_uid_sql, and _configured_* helpers."""
    import duckdb

    from fused_engine.cluster import incremental_common as ic_mod

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE uid_t (u VARCHAR, s VARCHAR); INSERT INTO uid_t VALUES ('FOO:1', NULL), ('SRC_A:2', '')"
        )
        s_def = ic_mod._normalize_uid_col_sql("u")
        s_lp = ic_mod._normalize_uid_col_sql(col_expr="u", lower_pfx=True, is_ms=False)
        s_ms = ic_mod._normalize_uid_col_sql(col_expr="u", lower_pfx=False, is_ms=True)
        s_both = ic_mod._normalize_uid_col_sql(col_expr="u", lower_pfx=True, is_ms=True)
        assert con.execute(f"SELECT {s_def} FROM uid_t").fetchall() == [("FOO:1",), ("A:2",)]
        assert con.execute(f"SELECT {s_lp} FROM uid_t").fetchall() == [("FOO:1",), ("a:2",)]
        assert con.execute(f"SELECT {s_ms} FROM uid_t").fetchall() == [("FOO:1",), ("A:2",)]
        assert con.execute(f"SELECT {s_both} FROM uid_t").fetchall() == [("foo:1",), ("a:2",)]

        q_def = ic_mod._qualify_uid_sql(col_expr="u", src_expr="s", source_canon_map=None, lower_pfx=True)
        assert con.execute(f"SELECT {q_def} FROM uid_t").fetchall() == [("foo:1",), ("a:2",)]
        q_nostrip = ic_mod._qualify_uid_sql("u", "'a'", None, strip_same_src_pfx=False)
        assert con.execute(f"SELECT {q_nostrip} FROM (VALUES ('a:1')) t(u)").fetchone() == ("a:a:1",)
    finally:
        con.close()

    bad_cfg: dict[str, Any] = {
        "sources": ["not_a_map", {"name": "src_a", "alias": "al_a", "table": "norm_t", "unique_id_col": "pk1"}]
    }
    assert ic_mod._configured_uid_cols(bad_cfg) == ("pk1",)
    assert ic_mod._configured_source_uid_map(bad_cfg) == {"a": "pk1", "al_a": "pk1", "t": "pk1"}
    assert ic_mod._configured_source_canon_map(bad_cfg) == {"a": "a", "al_a": "a", "t": "a"}


def test_incremental_common_ci_get_uid_order_and_extract() -> None:
    """Cover _ci_get, _lookup_src_uid_ci, _record_uid_order, and _extract_uid branches."""
    from fused_engine.cluster import incremental_common as ic_mod

    assert ic_mod._ci_get({"a": "  ", "b": "ok"}, "a", "b") == "ok"
    assert ic_mod._ci_get({"A": "ok", "B": "  "}, "b", "a") == "ok"
    assert ic_mod._ci_get({"a": 0}, "a") == 0
    assert ic_mod._ci_get({"A": None, "B": 0}, "a", "b") == 0
    assert ic_mod._ci_get({"a": "", "B": "  "}, "a", "b") is None

    assert ic_mod._lookup_src_uid_ci(None, "a", "a") is None
    assert ic_mod._lookup_src_uid_ci({"a": "pk"}, "", "") is None
    assert ic_mod._lookup_src_uid_ci({"A_0": "w1", "SrcA": "uid_a", "Z_9": "w2"}, "SrcA", "SrcA") == "uid_a"
    assert ic_mod._lookup_src_uid_ci({"raw_s": "uid_r"}, "alias", "raw_s") == "uid_r"

    sumap = {"a": "a_pk", "b": "b_pk"}
    scmap = {"a": "a", "b": "b"}
    assert ic_mod._record_uid_order({"source_dataset": None, "unique_id": "1"}, ("x",), sumap, scmap)[0] == (
        "unique_id",
        "x",
        "id",
    )
    assert ic_mod._record_uid_order({"source_dataset": "  ", "unique_id": "1"}, ("x",), sumap, scmap)[0] == (
        "unique_id",
        "x",
        "id",
    )
    assert ic_mod._record_uid_order(
        {"source_dataset": "c", "unique_id": "1"}, ("b_pk", "extra_pk", "a_pk"), sumap, scmap
    )[0] == ("extra_pk", "unique_id", "id", "b_pk", "a_pk")
    assert ic_mod._record_uid_order(
        {"source_dataset": "a", "unique_id": "1"}, ("a_pk", "b_pk", "extra_pk"), sumap, scmap
    ) == (("a_pk", "unique_id", "extra_pk", "id", "b_pk"), "a_pk")

    assert ic_mod._extract_uid({"unique_id": "u1"}, uid_cols=("", "unique_id")) == "u1"
    assert ic_mod._extract_uid({"UNIQUE_ID": "u9"}) == "u9"
    assert ic_mod._configured_source_canon_map({"sources": [{}]}) == {}


def test_incremental_common_qualify_bridge_and_arrow_cancel() -> None:
    """Cover _register_arrow_temp_table, _check_con_cancelled, _clusters_uid_sql, _qualify_uid, and bridge helpers."""
    import duckdb
    import pyarrow as pa

    from fused_engine.cluster import incremental_common as ic_mod

    con = duckdb.connect(":memory:")
    try:
        reg_names: list[str] = []
        orig_reg = con.register

        class _ConProxy:
            def __getattr__(self, name: str) -> Any:
                return getattr(con, name)

            def register(self, view_name: str, python_object: Any) -> Any:
                reg_names.append(view_name)
                return orig_reg(view_name, python_object)

        ic_mod._register_arrow_temp_table(
            _ConProxy(),  # type: ignore[arg-type]
            "tmp_arr",
            {"x": ["1"]},
            pa.schema([("x", pa.string())]),
        )
        assert len(reg_names) == 1
        assert len(reg_names[0].split("_arrow_")[-1]) == 8

        class _CancelCtx:
            def check_cancelled(self) -> None:
                raise RuntimeError("cancelled_ok")

        class _ConWithCtx:
            _ctx = _CancelCtx()

        with pytest.raises(RuntimeError, match="cancelled_ok"):
            ic_mod._check_con_cancelled(_ConWithCtx())  # type: ignore[arg-type]
        ic_mod._check_con_cancelled(con)

        assert ic_mod._clusters_uid_sql({"unique_id"}) == 'CAST("unique_id" AS VARCHAR)'
        assert "CASE WHEN" in ic_mod._clusters_uid_sql({"unique_id"}, source_canon_map={"a": "a"})
        con.execute(
            "CREATE TABLE cl_s (source_dataset VARCHAR, unique_id VARCHAR); INSERT INTO cl_s VALUES (NULL, 'FOO:1')"
        )
        sql_sd = ic_mod._clusters_uid_sql({"source_dataset", "unique_id"}, lower_pfx=True)
        assert con.execute(f"SELECT {sql_sd} FROM cl_s").fetchone() == ("foo:1",)
    finally:
        con.close()

    assert ic_mod._qualify_uid("1", "  ", True) == "1"
    assert ic_mod._qualify_uid("src_alias:1", "a", True, {"alias": "a"}) == "a:1"
    assert ic_mod._qualify_uid("SRC_X:1", "", True) == "X:1"
    assert ic_mod._qualify_uid("Foo:1", "", True) == "Foo:1"
    assert ic_mod._qualify_uid("norm_a:1", "", True) == "a:1"
    assert ic_mod._qualify_uid("alias:1", None, True, {"alias": "CanonA"}) == "CanonA:1"

    assert ic_mod._uid_cmp_key("A:1", is_ms=True, src_canon_map=None) == "a:1"
    assert ic_mod._uid_cmp_key("A:1", is_ms=False, src_canon_map={"a": "A"}) == "a:1"
    assert ic_mod._resolved_target_uid({"target_uid": "1", "target_source_dataset": "b"}, False, {"a": "a"}) == "b:1"
    assert ic_mod._is_cross_source_pair("a:1", "2") is True
    assert ic_mod._is_cross_source_pair("a:1:x", "a:2:y") is False
    assert ic_mod._is_cross_source_pair("a:1:x", "b:1:y") is True
    assert ic_mod._bare_from_qualified("A:1", "a", "raw", is_ms=True) == "1"
    assert ic_mod._bare_from_qualified("b:1", "a", "raw", is_ms=True) == "raw"
    assert ic_mod._bare_from_qualified("z:1", "a", "raw", is_ms=True) == "raw"
    assert ic_mod._bridge_src_and_bare_uid("a:b:1", {}, {"a": "a"}, is_ms=True) == ("a", "b:1")
    assert ic_mod._bridge_src_and_bare_uid("a:1", {}, {}, is_ms=False) == ("delta", "a:1")


def test_incremental_common_discovery_multisource_and_model_version(tmp_path: Path) -> None:
    """Cover _discover_existing_entity_tables, _effective_source_canon_map, _has_multisource_edges, and model version helpers."""
    from fused_engine.cluster import incremental_common as ic_mod
    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

    with ProjectStore(tmp_path / "ic_disc") as st:
        st.initialize_layout("IcDisc")
        con = st.get_duckdb_cursor()
        try:
            con.execute(
                "CREATE TABLE norm_a (unique_id VARCHAR); "
                "CREATE TABLE src_a (unique_id VARCHAR); "
                "CREATE TABLE src_b (unique_id VARCHAR); "
                "CREATE TABLE custom_t (unique_id VARCHAR);"
            )
            st.write_config({**st.read_config(), "sources": ["bad", {"name": "", "table": "custom_t"}]})
            tbls = ic_mod._discover_existing_entity_tables(con, st, None)
            assert tbls == ["norm_a", "custom_t", "src_b"]
            ecmap = ic_mod._effective_source_canon_map(con, st, None)
            assert ecmap["a"] == "a"
            assert ecmap["b"] == "b"

            con.execute("CREATE TABLE e_one_src (source_dataset_l VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR)")
            assert ic_mod._has_multisource_edges(con, st, {}, "e_one_src", explicit_single_dedupe=False) is False
            con.execute(
                "CREATE TABLE e_row2 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR); "
                "INSERT INTO e_row2 VALUES ('a', '1', 'a', '2'), ('a', '2', 'b', '3');"
            )
            assert ic_mod._has_multisource_edges(con, st, {}, "e_row2", explicit_single_dedupe=True) is True
            con.execute(
                "DELETE FROM e_row2 WHERE source_dataset_r = 'b'; INSERT INTO e_row2 VALUES ('b', '4', 'b', '5');"
            )
            assert ic_mod._has_multisource_edges(con, st, {}, "e_row2", explicit_single_dedupe=True) is False
            assert ic_mod._has_multisource_edges(con, st, {}, "e_row2", explicit_single_dedupe=False) is True

            con.execute(
                "CREATE TABLE cl_plain (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_plain VALUES ('c1', '1')"
            )
            st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}]})
            assert ic_mod._detect_multisource(con, st, "cl_plain", "missing_edges") is False
        finally:
            con.close()

        with st.uow() as s:
            s.add_all(
                [
                    ModelVersion(version="v0001", kind="em", applied=False, threshold_weight=0.0, settings_json={}),
                    ModelVersion(version="v0002", kind="em", applied=True, threshold_weight=0.0, settings_json={}),
                ]
            )
        assert ic_mod._resolve_active_model_version(st) == "v0002"
        assert ic_mod._should_mount_active_clusters(st, "".join(["clus", "ters"])) is True
        assert ic_mod._should_mount_active_clusters(st, "a_clusters") is False
        assert ic_mod._should_mount_active_clusters(st, "clusters_v0001", model_version="v0002") is True
        assert ic_mod._should_mount_active_clusters(st, "clusters_v0001") is False
        assert ic_mod._should_mount_active_clusters(st, "clusters_v0003") is False

        class _CfgOnlyStore:
            def read_config(self) -> dict[str, Any]:
                return {"active_model_version": "v0009"}

        assert ic_mod._resolve_active_model_version(_CfgOnlyStore()) == "v0009"  # type: ignore[arg-type]
        assert ic_mod._resolve_active_model_version(None) is None


def test_drift_hungarian_components_ties_and_thresholds() -> None:
    """Kill mutants in _cluster_overlaps, _decompose_bipartite_components, _greedy_match_component, and _solve_hungarian_component."""
    from fused_engine.cluster import incremental_drift as drift_mod

    assert drift_mod._cluster_overlaps({"a", "b", "c", "d"}, {"a": [0], "b": [0, 1], "c": [0], "d": [2]}) == {
        0: 3,
        1: 1,
        2: 1,
    }

    comps_merge = drift_mod._decompose_bipartite_components([(0, 1, 1.0), (1, 1, 1.0)], n_old=5)
    assert len(comps_merge) == 1
    non_interned = int("300")
    non_interned_2 = int("299") + 1
    assert non_interned is not non_interned_2
    comps_id = drift_mod._decompose_bipartite_components([(non_interned, 0, 1.0), (non_interned_2, 1, 1.0)], n_old=400)
    assert len(comps_id) == 1
    assert len(comps_id[0]) == 2

    res_tie1: list[str | None] = [None, None]
    drift_mod._greedy_match_component([(1, 0, 2.0), (0, 1, 2.0), (0, 0, 2.0)], ["old0", "old1"], res_tie1)
    assert res_tie1 == ["old0", None]
    res_tie2: list[str | None] = [None, None]
    drift_mod._greedy_match_component([(0, 1, 2.0), (0, 0, 2.0)], ["old0", "old1"], res_tie2)
    assert res_tie2 == ["old0", None]

    res_empty: list[str | None] = [None]
    drift_mod._solve_hungarian_component([], ["o0"], res_empty, max_component_size=10)
    assert res_empty == [None]
    res_two: list[str | None] = [None, None]
    drift_mod._solve_hungarian_component([(0, 0, 1.0), (1, 1, 1.0)], ["o0", "o1"], res_two, max_component_size=10)
    assert res_two == ["o0", "o1"]

    edges_2x3 = [(0, 0, 6.0), (1, 0, 4.0), (0, 1, 4.0), (1, 2, 0.1)]
    res_greedy_cap: list[str | None] = [None, None, None]
    drift_mod._solve_hungarian_component(edges_2x3, ["c0", "c1"], res_greedy_cap, max_component_size=4)
    assert res_greedy_cap == ["c0", None, "c1"]

    edges_3x2 = [(0, 0, 6.0), (1, 0, 4.0), (0, 1, 4.0), (2, 1, 0.1)]
    res_exact_cap: list[str | None] = [None, None]
    drift_mod._solve_hungarian_component(edges_3x2, ["c0", "c1", "c2"], res_exact_cap, max_component_size=5)
    assert res_exact_cap == ["c1", "c0"]

    old_m = {"c0": {f"a{i}" for i in range(6)}, "c1": {f"b{i}" for i in range(4)}, "c2": {"z0"}}
    new_m = [{f"a{i}" for i in range(4)} | {f"b{i}" for i in range(4)}, {f"a{i}" for i in range(4, 6)} | {"z0"}]
    assert match_cluster_ids_hungarian(old_m, new_m, max_component_size=5) == ["c1", "c0"]


def test_drift_ref_moments_standardize_and_logistic_l2() -> None:
    """Kill mutants in _ref_moments, _standardize_component, and _fit_logistic_l2."""
    from fused_engine.cluster import incremental_drift as drift_mod

    means_half, scales_half = drift_mod._ref_moments([[0.0], [1.0]])
    assert means_half == [pytest.approx(0.5)]
    assert scales_half == [pytest.approx(0.5)]

    _, scales_tiny = drift_mod._ref_moments([[0.0]] * 99 + [[5e-6]])
    assert scales_tiny == [1.0]

    _, scales_huge = drift_mod._ref_moments([[1e308, 1e200], [1e308 - 1e300, 1e200 - 1e192]])
    assert all(math.isfinite(s) and s > 0.0 for s in scales_huge)

    assert drift_mod._standardize_component(float("inf"), 0.0, 1.0) == 1e6
    assert drift_mod._standardize_component(float("-inf"), 0.0, 1.0) == -1e6
    assert drift_mod._standardize_component(1e7, 0.0, 1.0) == 1e6
    assert drift_mod._standardize_component(-1e7, 0.0, 1.0) == -1e6

    th1, b1 = drift_mod._fit_logistic_l2([[2.0], [3.0]], [[-1.0], [-2.0]], l2_reg=0.05)
    assert th1[0] == pytest.approx(1.5713035715890264, abs=1e-12)
    assert b1 == pytest.approx(-0.436130758667959, abs=1e-12)

    th2, b2 = drift_mod._fit_logistic_l2([[0.5]], [[-0.5]], l2_reg=0.1, lr=5.0, epochs=1)
    assert th2[0] == pytest.approx(0.6060606060606061, abs=1e-12)
    assert b2 == pytest.approx(0.0, abs=1e-12)

    th_inf, b_inf = drift_mod._fit_logistic_l2([[1e200]], [[-1e200]], l2_reg=0.0, lr=1.0, epochs=1)
    assert th_inf == [0.0]
    assert b_inf == 0.0

    th_neg_lip, b_neg_lip = drift_mod._fit_logistic_l2([[0.5]], [[-0.5]], l2_reg=-1.0, lr=0.5, epochs=1)
    assert th_neg_lip[0] == pytest.approx(0.125, abs=1e-12)
    assert b_neg_lip == pytest.approx(0.0, abs=1e-12)


def test_drift_ec2st_binomial_reservoir_and_monitor_edges() -> None:
    """Kill mutants in binomial e-value, parameter validation, reservoir sampling, and SequentialEC2STMonitor."""
    from fused_engine.cluster import incremental_drift as drift_mod

    assert drift_mod._binomial_log_e_value(0, -1, (0.6,)) == 0.0
    assert drift_mod._binomial_e_value(5000, 5000, (0.8,)) == pytest.approx(math.exp(700.0))

    with pytest.raises(ValueError, match="alpha"):
        SequentialEC2STMonitor([[0.0], [1.0]], alpha=1.5)
    with pytest.raises(ValueError, match="alternatives"):
        SequentialEC2STMonitor([[0.0], [1.0]], alternatives=(1.5,))

    res, dim = drift_mod._reservoir_sample_reference([[1.0], [2.0], [3.0]], 2, random.Random(1))
    assert (res, dim) == ([[3.0], [2.0]], 1)

    pts = [[0.0, 0.1, 0.2], [1.0, 0.2, 0.3], [2.0, 0.3, 0.4], [3.0, 0.4, 0.5]]
    mon_def = SequentialEC2STMonitor(pts)
    mon_42 = SequentialEC2STMonitor(pts, seed=42)
    assert (mon_def._l2_reg, mon_def.bias) == (0.1, 0.0)
    assert mon_def._ref_train == mon_42._ref_train
    assert len(mon_def.top_drift_features()) == 2

    mon_cap = SequentialEC2STMonitor([[float(i)] for i in range(10_001)], split_reference=False, seed=42)
    assert len(mon_cap._ref_train) == 10_000

    sampled = mon_def._sample_ref_slice([[float(i), 0.0, 0.0] for i in range(5)], 3)
    assert len({tuple(r) for r in sampled}) == 3

    mon_slice = SequentialEC2STMonitor([[float(i), 0.0] for i in range(12)], seed=1)
    assert mon_slice._consume_eval_slice(1) == mon_slice._ref_eval[0:1]
    assert mon_slice._consume_eval_slice(6) == mon_slice._ref_eval[1:6]
    assert mon_slice._eval_cursor == 6
    mon_slice._eval_cursor = 5
    assert mon_slice._consume_eval_slice(1) == [mon_slice._ref_eval[-1]]

    assert len(mon_slice._resolve_eval_ref(1, [[0.0, 0.0], [1.0, 1.0]])) == 1
    assert mon_slice._eval_pairwise([[0.0, 0.0]] * 11, [[0.0, 0.0]] * 11) == 5

    with pytest.raises(ValueError, match="vector"):
        mon_slice.update([], fresh_reference_vectors=[[float("nan"), 0.0]])
    mon_unfit = SequentialEC2STMonitor([[0.0, 0.0], [1.0, 1.0]], split_reference=False, seed=1)
    with pytest.raises(ValueError, match="fresh_reference_vectors"):
        mon_unfit.update([[0.0, 0.0], [1.0, 1.0]], fresh_reference_vectors=[[0.0, 0.0]])


def test_drift_online_em_gating_and_prior_shift_boundaries() -> None:
    """Kill mutants in update_online_em_m_gated and compute_prior_shift_bits."""
    assert update_online_em_m_gated(0.2, 0.9, 0, consecutive_shocks=1) == (0.2, False)
    _, ok_p2 = update_online_em_m_gated(0.2, 0.9, 0, consecutive_shocks=0, shock_patience=2)
    assert ok_p2 is False

    bad_kwargs: tuple[dict[str, Any], ...] = (
        {"eta_floor": -0.5},
        {"alpha_decay": -0.5},
        {"consecutive_shocks": -1},
        {"shock_patience": 0},
    )
    for bad_kw in bad_kwargs:
        with pytest.raises(ValueError, match="shock_threshold"):
            update_online_em_m_gated(0.5, 0.5, 0, **bad_kw)

    assert update_online_em_m_gated(0.2, 0.9, 0, consecutive_shocks=1, shock_patience=2)[1] is True
    assert update_online_em_m_gated(0.2, 0.9, 0, consecutive_shocks=2, shock_patience=4) == (0.2, False)
    assert update_online_em_m_gated(0.2, 0.9, 0, consecutive_shocks=3, shock_patience=3)[1] is True

    assert compute_prior_shift_bits(10, 5, n_base_other=40, n_curr_other=5) == pytest.approx(1.0)
    assert compute_prior_shift_bits(10, -2) == 0.0
    assert compute_prior_shift_bits(10, 5, link_only=True, n_base_other=40, n_curr_other=None) == pytest.approx(1.0)
    assert compute_prior_shift_bits(10, 5, link_only=True, n_base_other=0, n_curr_other=5) == 0.0
    assert compute_prior_shift_bits(10, 5, link_only=True, n_base_other=10, n_curr_other=0) == 0.0
    assert compute_prior_shift_bits(10, 5, link_only=True, n_base_other=1, n_curr_other=5) == pytest.approx(1.0)
    assert compute_prior_shift_bits(10, 5, link_only=True, n_base_other=10, n_curr_other=1) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="prior_match_prob"):
        compute_prior_shift_bits(10, 5, prior_match_prob=-0.5)


def test_incremental_common_src_discovery_and_edge_cols() -> None:
    """Kill remaining non-equivalent mutants in incremental_common discovery and 2-col edges."""
    import duckdb

    from fused_engine.cluster import incremental_common as ic_mod

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE src_only (unique_id VARCHAR); CREATE TABLE norm_a (unique_id VARCHAR);")
        tbls = ic_mod._discover_existing_entity_tables(con, None, {"sources": [{"name": "only"}]})
        assert "src_only" in tbls
        cmap = ic_mod._effective_source_canon_map(con, None, {"sources": [{"name": "SalesA", "table": "norm_a"}]})
        assert cmap["a"] == "SalesA"

        con.execute(
            "CREATE TABLE e_two_cols (source_dataset_l VARCHAR, source_dataset_r VARCHAR); "
            "INSERT INTO e_two_cols VALUES ('a', 'b');"
        )
        assert ic_mod._has_multisource_edges(con, None, {}, "e_two_cols", explicit_single_dedupe=False) is True
    finally:
        con.close()
