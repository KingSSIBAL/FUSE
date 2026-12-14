"""Targeted unit and Hypothesis regression tests for PR #43 export, MI, and FD-survivorship findings."""

from __future__ import annotations

import json
import math
import random
import threading
from typing import TYPE_CHECKING, Any

from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

import duckdb
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.export import (
    execute_clusters_export_job,
    intra_cluster_weights_cte_sql,
    pool_rubin_rules,
    preview_golden_records,
    resolve_cluster_golden_record,
    resolve_golden_record_fd_mpd,
    run_export_job,
)
from fused_engine.jobs.context import JobContext
from fused_engine.schemas.project_config import SurvivorshipConfig


def test_pr43_16_posterior_mi_no_er_percolation_and_proper_triangle_and_delta_var(temp_project_store: Any) -> None:
    """PR43-16: Prevent supercritical ER percolation, triangle closure bias, and invalid p(1-p)/N dup_var."""
    con = temp_project_store.get_duckdb_connection()

    # 1. Supercritical ER graph: K_100 with p=0.05 on all 4,950 pairs (old code: dup~0.981, mean_sz~69.17)
    con.execute(
        "CREATE OR REPLACE TABLE clusters AS SELECT 'c' || i::VARCHAR AS cluster_id, 'u' || printf('%03d', i) AS unique_id, 'N' || i::VARCHAR AS name FROM range(100) t(i)"
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs AS SELECT 'u' || printf('%03d', a.i) AS unique_id_l, 'u' || printf('%03d', b.i) AS unique_id_r, 0.05::DOUBLE AS match_probability FROM range(100) a(i), range(100) b(i) WHERE a.i < b.i"
    )
    out_k100 = run_export_job(
        JobContext(
            "j_pr43_16_k100",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "pr43_16_k100.parquet",
                "mi_imputations": 8,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    pooled_k100 = json.loads(out_k100.with_name(f"{out_k100.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    max_csz_row = con.execute(
        f"SELECT MAX(cnt) FROM (SELECT imputation_id, cluster_id, COUNT(*) AS cnt FROM read_parquet('{out_k100.as_posix()}') GROUP BY 1, 2)"
    ).fetchone()
    assert pooled_k100["duplicate_rate"]["q_bar"] < 0.55
    assert pooled_k100["mean_cluster_size"]["q_bar"] < 3.0
    assert int((max_csz_row or [999])[0]) <= 6

    # 2. Proper triangle posterior: K_3 with p=0.5 -> P(A~B) ~ 0.50 (NOT 0.625 closure inflation or 0.746 XOR bias)
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR); "
        "INSERT INTO clusters VALUES ('c1', 'A', 'A'), ('c2', 'B', 'B'), ('c3', 'C', 'C')"
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('A', 'B', 0.5), ('B', 'C', 0.5), ('A', 'C', 0.5)"
    )
    out_tri = run_export_job(
        JobContext(
            "j_pr43_16_tri",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "pr43_16_tri.parquet",
                "mi_imputations": 150,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    co_ab_row = con.execute(
        f"SELECT AVG(CASE WHEN a.cluster_id = b.cluster_id THEN 1.0 ELSE 0.0 END) "
        f"FROM read_parquet('{out_tri.as_posix()}') a "
        f"JOIN read_parquet('{out_tri.as_posix()}') b "
        f"ON a.imputation_id = b.imputation_id AND a.unique_id = 'A' AND b.unique_id = 'B'"
    ).fetchone()
    p_ab = float((co_ab_row or [0.0])[0])
    assert 0.38 <= p_ab <= 0.58

    # 3. Valid Delta-method cluster-level within-variance for duplicate_rate = 1 - 1/mean_sz
    # 3a. Equal-size clusters (3 exact pairs, N=6, K=3): ss_total=0 -> u_bar == 0.0 (NOT p(1-p)/N = 0.0417)
    con.execute(
        "CREATE OR REPLACE TABLE clusters AS SELECT 'c' || i::VARCHAR AS cluster_id, 'u' || i::VARCHAR AS unique_id, 'N' || i::VARCHAR AS name FROM range(6) t(i)"
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('u0', 'u1', 1.0), ('u2', 'u3', 1.0), ('u4', 'u5', 1.0)"
    )
    out_eq = run_export_job(
        JobContext(
            "j_pr43_16_eq",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "pr43_16_eq.parquet",
                "mi_imputations": 3,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    pooled_eq = json.loads(out_eq.with_name(f"{out_eq.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled_eq["duplicate_rate"]["q_bar"] == pytest.approx(0.5)
    assert pooled_eq["duplicate_rate"]["u_bar"] == pytest.approx(0.0)

    # 3b. Heterogeneous cluster sizes [4, 2, 1] (N=7, K=3, mean_sz=7/3): u_bar == size_var / mean_sz^4 = 9/343
    con.execute(
        "CREATE OR REPLACE TABLE clusters AS SELECT 'c' || i::VARCHAR AS cluster_id, 'u' || i::VARCHAR AS unique_id, 'N' || i::VARCHAR AS name FROM range(1, 8) t(i)"
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('u1', 'u2', 1.0), ('u2', 'u3', 1.0), ('u3', 'u4', 1.0), ('u5', 'u6', 1.0)"
    )
    out_het = run_export_job(
        JobContext(
            "j_pr43_16_het",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "pr43_16_het.parquet",
                "mi_imputations": 3,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    pooled_het = json.loads(out_het.with_name(f"{out_het.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled_het["duplicate_rate"]["u_bar"] == pytest.approx(9.0 / 343.0, rel=1e-12)


def test_pr43_18_posterior_mi_decorrelates_edges_across_seeds(temp_project_store: Any) -> None:
    """PR43-18: Pairs sharing endpoints (A,B)/(A,C) and disjoint pairs are decorrelated across seeds (no XOR-linearity)."""
    con = temp_project_store.get_duckdb_connection()
    # 1. Shared-endpoint pairs (A, B) and (A, C) at p=0.5 (old DuckDB hash(s,u,v) gave corr(AB, AC) ~ -0.87/-1.0)
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR); "
        "INSERT INTO clusters VALUES ('c1', 'A', 'A'), ('c2', 'B', 'B'), ('c3', 'C', 'C')"
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('A', 'B', 0.5), ('A', 'C', 0.5)"
    )
    out_shared = run_export_job(
        JobContext(
            "j_pr43_18_shared",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "pr43_18_shared.parquet",
                "mi_imputations": 200,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    shared_rows = con.execute(
        f"""
        WITH per_imp AS (
            SELECT imputation_id,
                   MAX(CASE WHEN unique_id = 'A' THEN cluster_id END) = MAX(CASE WHEN unique_id = 'B' THEN cluster_id END) AS ab,
                   MAX(CASE WHEN unique_id = 'A' THEN cluster_id END) = MAX(CASE WHEN unique_id = 'C' THEN cluster_id END) AS ac
            FROM read_parquet('{out_shared.as_posix()}')
            GROUP BY imputation_id
        )
        SELECT CASE WHEN ab THEN 1.0 ELSE 0.0 END, CASE WHEN ac THEN 1.0 ELSE 0.0 END FROM per_imp
        """
    ).fetchall()
    sxs, sys_ = [float(r[0]) for r in shared_rows], [float(r[1]) for r in shared_rows]
    msx, msy = sum(sxs) / len(sxs), sum(sys_) / len(sys_)
    sdx = math.sqrt(sum((x - msx) ** 2 for x in sxs))
    sdy = math.sqrt(sum((y - msy) ** 2 for y in sys_))
    corr_shared = sum((x - msx) * (y - msy) for x, y in zip(sxs, sys_, strict=True)) / (sdx * sdy)
    assert abs(corr_shared) < 0.35

    # 2. Disjoint size-2 pairs (SQL double-hash path) must also have |corr| < 0.25 across seeds
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR); "
        "INSERT INTO clusters VALUES ('c1', 'A', 'A'), ('c2', 'B', 'B'), ('c3', 'C', 'C'), ('c4', 'D', 'D')"
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('A', 'B', 0.5), ('C', 'D', 0.5)"
    )
    out = run_export_job(
        JobContext(
            "j_pr43_18",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "pr43_18.parquet",
                "mi_imputations": 200,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    rows = con.execute(
        f"""
        WITH per_imp AS (
            SELECT imputation_id,
                   MAX(CASE WHEN unique_id = 'A' THEN cluster_id END) = MAX(CASE WHEN unique_id = 'B' THEN cluster_id END) AS ab,
                   MAX(CASE WHEN unique_id = 'C' THEN cluster_id END) = MAX(CASE WHEN unique_id = 'D' THEN cluster_id END) AS cd
            FROM read_parquet('{out.as_posix()}')
            GROUP BY imputation_id
        )
        SELECT CASE WHEN ab THEN 1.0 ELSE 0.0 END, CASE WHEN cd THEN 1.0 ELSE 0.0 END FROM per_imp
        """
    ).fetchall()
    xs = [float(r[0]) for r in rows]
    ys = [float(r[1]) for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    corr = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / (sx * sy)
    assert abs(corr) < 0.25


def test_pr43_21_pool_rubin_rules_extreme_finite_floats() -> None:
    """PR43-21: 1e160 estimates never raise OverflowError and 1e308 within-variances emit strict JSON (no inf/-inf)."""
    res_big_est = pool_rubin_rules([0.0, 1e160], [0.0, 0.0])
    assert json.dumps(res_big_est, allow_nan=False)
    assert res_big_est["q_bar"] == pytest.approx(5e159)
    assert res_big_est["se"] is not None
    assert math.isfinite(res_big_est["se"])
    assert res_big_est["se"] > 0.0
    assert res_big_est["fmi"] == pytest.approx(1.0)
    assert res_big_est["q_bar"] is not None
    assert res_big_est["ci_95_low"] is not None
    assert res_big_est["ci_95_high"] is not None
    assert res_big_est["ci_95_low"] < res_big_est["q_bar"] < res_big_est["ci_95_high"]

    res_big_u = pool_rubin_rules([0.0, 0.0], [1e308, 1e308])
    assert json.dumps(res_big_u, allow_nan=False)
    assert res_big_u["u_bar"] == pytest.approx(1e308)
    assert res_big_u["t_var"] == pytest.approx(1e308)
    assert res_big_u["se"] == pytest.approx(1e154)
    assert res_big_u["ci_95_low"] is not None
    assert res_big_u["ci_95_high"] is not None
    assert math.isfinite(res_big_u["ci_95_low"])
    assert math.isfinite(res_big_u["ci_95_high"])


@given(
    estimates=st.lists(
        st.floats(min_value=-1e305, max_value=1e305, allow_nan=False, allow_infinity=False), min_size=2, max_size=6
    ),
    within=st.lists(
        st.floats(min_value=0.0, max_value=1e308, allow_nan=False, allow_infinity=False), min_size=2, max_size=6
    ),
)
@settings(max_examples=capped_examples(50), deadline=None)
def test_pr43_21_prop_pool_rubin_rules_strict_json_extreme_ranges(estimates: list[float], within: list[float]) -> None:
    """PR43-21 property: pool_rubin_rules never overflows and always emits strict JSON across extreme float64 inputs."""
    n = min(len(estimates), len(within))
    res = pool_rubin_rules(estimates[:n], within[:n])
    assert json.dumps(res, allow_nan=False)
    for val in res.values():
        assert val is None or math.isfinite(val)


def test_pr43_17_fd_q_dep_frequency_order_and_column_strategies_preserve_fds(temp_project_store: Any) -> None:
    """PR43-17: q_dep keeps highest-frequency FD tuple (not lexicographic min) and column_strategies cannot re-break FDs."""
    con = temp_project_store.get_duckdb_connection()
    # 1. Frequency-500 ('99999', 'Metro') must beat frequency-1 ('00001', 'Metro') in q_dep lookup
    con.execute(
        """
        CREATE OR REPLACE TABLE clusters AS
        SELECT 'c_target' AS cluster_id, 'u_t1' AS unique_id, NULL::VARCHAR AS zip, 'Metro' AS city
        UNION ALL SELECT 'c_target', 'u_t2', NULL::VARCHAR, 'Metro'
        UNION ALL SELECT 'c_rare', 'u_r1', '00001', 'Metro'
        UNION ALL SELECT 'c_freq_' || i::VARCHAR, 'u_f_' || i::VARCHAR, '99999', 'Metro' FROM range(500) t(i)
        """
    )
    surv = SurvivorshipConfig(enabled=True, default_strategy="fd_mpd", fd_groups=[["zip", "city"]])
    prev = preview_golden_records(con, temp_project_store, surv, limit=5)
    target = next(item["golden_record"] for item in prev["preview"] if item["cluster_id"] == "c_target")
    assert target == {"zip": "99999", "city": "Metro"}

    # 2. column_strategies override on an FD column must never produce a franken-record violating the FD
    recs = [
        {"source_dataset": "s_low", "zip": "10001", "city": "New York"},
        {"source_dataset": "s_low", "zip": "10001", "city": "New York"},
        {"source_dataset": "s_high", "zip": "90210", "city": "Los Angeles"},
    ]
    valid_fds: dict[tuple[str, ...], list[tuple[Any, ...]]] = {
        ("zip", "city"): [("10001", "New York"), ("90210", "Los Angeles")]
    }
    cfg = SurvivorshipConfig(
        enabled=True,
        default_strategy="medoid",
        source_priority=["s_high", "s_low"],
        column_strategies={"city": "source_priority"},
        fd_groups=[["zip", "city"]],
    )
    golden, _ = resolve_cluster_golden_record(recs, ("zip", "city"), cfg, valid_fd_by_group=valid_fds)
    assert (golden["zip"], golden["city"]) in valid_fds[("zip", "city")]
    assert golden == {"zip": "90210", "city": "Los Angeles"}


def test_pr43_19_dedupe_only_multisource_no_alphabetical_overwrite(temp_project_store: Any) -> None:
    """PR43-19 (F-117): 2-source dedupe_only without source_dataset preserves primary source order and never overwrites z_first with a_second."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE TABLE src_z_first (unique_id VARCHAR, full_name VARCHAR, city VARCHAR)")
    con.executemany("INSERT INTO src_z_first VALUES (?, ?, ?)", [("u1", "Alice Z", "Manila"), ("u2", "Bob Z", "Cebu")])
    con.execute("CREATE OR REPLACE TABLE src_a_second (unique_id VARCHAR, full_name VARCHAR, city VARCHAR)")
    con.executemany(
        "INSERT INTO src_a_second VALUES (?, ?, ?)", [("u1", "Corrupt A", "WrongCity"), ("d1", "Delta A", "Makati")]
    )
    con.execute("CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
    con.executemany("INSERT INTO clusters VALUES (?, ?)", [("c1", "u1"), ("c1", "d1"), ("c2", "u2")])
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)"
    )
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?)", [("u1", "d1", 0.9)])

    cfg = temp_project_store.read_config()
    cfg["link_mode"] = "dedupe_only"
    cfg["sources"] = [{"name": "z_first"}, {"name": "a_second"}]
    surv = SurvivorshipConfig(
        enabled=True, default_strategy="source_priority", source_priority=["z_first", "a_second"], conflict_audit=True
    )
    cfg["survivorship"] = surv.model_dump(mode="json")
    temp_project_store.write_config(cfg)

    prev = preview_golden_records(con, temp_project_store, surv, limit=10)
    by_cid = {item["cluster_id"]: item["golden_record"] for item in prev["preview"]}
    assert by_cid["c1"] == {"full_name": "Alice Z", "city": "Manila"}
    assert by_cid["c2"] == {"full_name": "Bob Z", "city": "Cebu"}

    # Prefixed UIDs in 2-source dedupe_only must still use composite keys cleanly
    con.execute("CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
    con.executemany("INSERT INTO clusters VALUES (?, ?)", [("c1", "z_first:u1"), ("c1", "a_second:u1")])
    prev_pref = preview_golden_records(con, temp_project_store, surv, limit=10)
    assert prev_pref["preview"][0]["golden_record"] == {"full_name": "Alice Z", "city": "Manila"}
    assert prev_pref["preview"][0]["conflict_count"] == 2


def test_pr43_77_fd_mpd_docstring_accurately_documents_heuristic() -> None:
    """PR43-77: resolve_golden_record_fd_mpd docstring accurately documents the medoid-anchored log-support heuristic."""
    doc = (resolve_golden_record_fd_mpd.__doc__ or "").lower()
    assert "heuristic" in doc
    assert "exact unary-fd mpd" not in doc


def test_pr43_104_survivorship_nan_equality_and_strict_json_audit(temp_project_store: Any) -> None:
    """PR43-104: Repeated NaN values do not trigger false conflicts and audit JSON never emits non-JSON NaN."""
    surv = SurvivorshipConfig(enabled=True, default_strategy="medoid", conflict_audit=True)
    _, conflicts_same_nan = resolve_cluster_golden_record(
        [{"score": float("nan")}, {"score": float("nan")}], ("score",), surv
    )
    assert conflicts_same_nan == []

    _, conflicts_mixed = resolve_cluster_golden_record([{"score": 1.0}, {"score": float("nan")}], ("score",), surv)
    assert len(conflicts_mixed) == 1
    assert json.dumps(conflicts_mixed, allow_nan=False)

    # End-to-end golden export with NaN columns emits strict JSON in conflict_audit_json
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, score DOUBLE)")
    con.execute(
        "INSERT INTO clusters VALUES ('c_nan', 'u1', 'nan'::DOUBLE), ('c_nan', 'u2', 'nan'::DOUBLE), "
        "('c_mix', 'u3', 1.0), ('c_mix', 'u4', 'nan'::DOUBLE)"
    )
    cfg = temp_project_store.read_config()
    cfg["survivorship"] = surv.model_dump(mode="json")
    temp_project_store.write_config(cfg)
    out = run_export_job(
        JobContext(
            "j_pr43_104",
            "export",
            {"export_type": "golden_records", "format": "parquet", "destination_path": "pr43_104.parquet"},
            temp_project_store,
            threading.Event(),
        )
    )
    rows = {
        r[0]: (r[1], r[2])
        for r in con.execute(
            f"SELECT cluster_id, conflict_count, conflict_audit_json FROM read_parquet('{out.as_posix()}')"
        ).fetchall()
    }
    assert rows["c_nan"][0] == 0
    assert rows["c_mix"][0] == 1
    assert rows["c_mix"][1].index('"candidates":') < rows["c_mix"][1].index('"chosen":')
    assert rows["c_mix"][1].index('"chosen":') < rows["c_mix"][1].index('"column":')
    assert rows["c_mix"][1].index('"column":') < rows["c_mix"][1].index('"strategy":')
    parsed = json.loads(rows["c_mix"][1])
    assert json.dumps(parsed, allow_nan=False)


def test_pr43_109_overlapping_chained_fd_groups_jointly_consistent(temp_project_store: Any) -> None:
    """PR43-109: Chained FD groups (zip->city, city->state) are resolved jointly without violating earlier FDs."""
    recs = [
        {"zip": "10001", "city": "New York", "state": "CA"},
        {"zip": "10001", "city": "Beverly Hills", "state": "CA"},
        {"zip": "90210", "city": "Beverly Hills", "state": "CA"},
    ]
    valid_fds: dict[tuple[str, ...], list[tuple[Any, ...]]] = {
        ("zip", "city"): [("10001", "New York"), ("90210", "Beverly Hills")],
        ("city", "state"): [("New York", "NY"), ("Beverly Hills", "CA")],
    }
    cfg = SurvivorshipConfig(enabled=True, default_strategy="fd_mpd", fd_groups=[["zip", "city"], ["city", "state"]])
    golden, _ = resolve_cluster_golden_record(recs, ("zip", "city", "state"), cfg, valid_fd_by_group=valid_fds)
    assert (golden["zip"], golden["city"]) in valid_fds[("zip", "city")]
    assert (golden["city"], golden["state"]) in valid_fds[("city", "state")]

    # End-to-end DuckDB chained FD resolution even when intermediate column (city) & state are NULL in target cluster
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        """
        CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, zip VARCHAR, city VARCHAR, state VARCHAR);
        INSERT INTO clusters VALUES
            ('c_chain', 'u1', '10001', NULL, NULL),
            ('c_chain', 'u2', '10001', NULL, NULL),
            ('c_ref1', 'u3', '10001', 'New York', 'NY'),
            ('c_ref2', 'u4', '90210', 'Beverly Hills', 'CA'),
            ('c_ref3', 'u5', '90210', 'Beverly Hills', 'CA');
        """
    )
    prev = preview_golden_records(con, temp_project_store, cfg, limit=5)
    c_chain = next(item["golden_record"] for item in prev["preview"] if item["cluster_id"] == "c_chain")
    assert c_chain == {"zip": "10001", "city": "New York", "state": "NY"}


def test_pr43_109_chained_fd_5000_tuple_scale_and_no_truncation() -> None:
    """PR43-109 scale: 5,000-tuple chained FDs resolve target at tail index 4999 in <2s without max_solutions truncation."""
    import time

    n = 5_000
    zip_city = [(f"Z{i:05d}", f"City{i:05d}") for i in range(n)]
    city_state_50 = [(f"City{i:05d}", f"ST{i % 50:02d}") for i in range(n)]
    city_state_same = [(f"City{i:05d}", "CA") for i in range(n)]
    cfg = SurvivorshipConfig(enabled=True, default_strategy="fd_mpd", fd_groups=[["zip", "city"], ["city", "state"]])

    # 1. 50 states (w2-verifier repro at index 4999 past 4096 cap)
    recs_50: list[dict[str, str | None]] = [
        {"zip": "Z04999", "city": "City04999", "state": "ST49"},
        {"zip": "Z04999", "city": None, "state": "ST49"},
    ]
    t0 = time.perf_counter()
    golden_50, _ = resolve_cluster_golden_record(
        recs_50,
        ("zip", "city", "state"),
        cfg,
        valid_fd_by_group={("zip", "city"): zip_city, ("city", "state"): city_state_50},
    )
    elapsed_50 = time.perf_counter() - t0
    assert golden_50 == {"zip": "Z04999", "city": "City04999", "state": "ST49"}
    assert elapsed_50 < 2.0

    # 2. All 5,000 tuples share one state ('CA') -> highest-support cluster match Z04999 still wins quickly
    recs_ca = [{"zip": "Z04999", "city": None, "state": "CA"}]
    t1 = time.perf_counter()
    golden_ca, _ = resolve_cluster_golden_record(
        recs_ca,
        ("zip", "city", "state"),
        cfg,
        valid_fd_by_group={("zip", "city"): zip_city, ("city", "state"): city_state_same},
    )
    elapsed_ca = time.perf_counter() - t1
    assert golden_ca == {"zip": "Z04999", "city": "City04999", "state": "CA"}
    assert elapsed_ca < 2.0


def test_pr43_110_intra_cluster_weights_filters_null_and_nonfinite(temp_project_store: Any) -> None:
    """PR43-110: intra_cluster_weights_cte_sql filters NULL/NaN/inf match_weight instead of coalescing to 0.0."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR)")
    con.executemany(
        "INSERT INTO clusters VALUES (?, ?, ?)",
        [("c_mix", "u1", "A"), ("c_mix", "u2", "B"), ("c_mix", "u3", "C"), ("c_bad", "u4", "D"), ("c_bad", "u5", "E")],
    )
    con.execute("CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
    con.execute(
        """
        INSERT INTO scored_pairs VALUES
            ('u1', 'u2', 2.5),
            ('u2', 'u3', 'nan'::DOUBLE),
            ('u1', 'u3', 'inf'::DOUBLE),
            ('u4', 'u5', NULL),
            ('u4', 'u5', '-inf'::DOUBLE)
        """
    )
    out = execute_clusters_export_job(
        JobContext(
            "j_pr43_110",
            "export",
            {"export_type": "clusters", "format": "parquet", "destination_path": "pr43_110.parquet"},
            temp_project_store,
            threading.Event(),
        )
    )
    rows = {
        r[0]: r[1:]
        for r in con.execute(
            f"SELECT DISTINCT cluster_id, min_weight, max_weight, mean_weight FROM read_parquet('{out.as_posix()}')"
        ).fetchall()
    }
    assert rows["c_mix"] == (2.5, 2.5, 2.5)
    assert rows["c_bad"] == (None, None, None)


def test_pr43_131_export_clusters_rejects_nonfinite_threshold(temp_project_store: Any) -> None:
    """PR43-131: Non-finite threshold is rejected before DuckDB SQL interpolation."""
    sp_info = (
        ["unique_id_l", "unique_id_r", "match_weight"],
        '"scored_pairs"',
        "CAST(s.unique_id_l AS VARCHAR)",
        "CAST(s.unique_id_r AS VARCHAR)",
    )
    for bad in ("nan", "inf", "-inf", "NaN", "Infinity"):
        with pytest.raises(ValueError, match="finite"):
            intra_cluster_weights_cte_sql(sp_info, bad)

    # Also verify end-to-end export view creation rejects non-finite model threshold_weight
    from fused_engine.storage.models import ModelVersion

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
    con.execute("INSERT INTO clusters VALUES ('c1', 'u1'), ('c1', 'u2')")
    con.execute("CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
    con.execute("INSERT INTO scored_pairs VALUES ('u1', 'u2', 3.0)")
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(ModelVersion(version="v_bad_th", kind="em", threshold_weight=float("inf"), applied=True))
        sess.commit()
    cfg = temp_project_store.read_config()
    cfg["active_model_version"] = "v_bad_th"
    temp_project_store.write_config(cfg)
    with pytest.raises(ValueError, match="finite"):
        execute_clusters_export_job(
            JobContext(
                "j_pr43_131",
                "export",
                {"export_type": "clusters", "format": "parquet", "destination_path": "pr43_131.parquet"},
                temp_project_store,
                threading.Event(),
            )
        )


def test_pr43_134_projected_out_fd_determinant_does_not_fabricate_rhs_fd(temp_project_store: Any) -> None:
    """PR43-134: Projecting out FD determinant (zip) must not promote city->state and rewrite Springfield MA -> IL."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        """
        CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, zip VARCHAR, city VARCHAR, state VARCHAR);
        INSERT INTO clusters VALUES
            ('c_il1', 'u1', '62701', 'Springfield', 'IL'),
            ('c_il2', 'u2', '62702', 'Springfield', 'IL'),
            ('c_il3', 'u3', '62703', 'Springfield', 'IL'),
            ('c_ma',  'u4', '01103', 'Springfield', 'MA');
        """
    )
    cfg = temp_project_store.read_config()
    cfg["survivorship"] = SurvivorshipConfig(
        enabled=True, default_strategy="fd_mpd", fd_groups=[["zip", "city", "state"]], conflict_audit=True
    ).model_dump(mode="json")
    temp_project_store.write_config(cfg)

    out = run_export_job(
        JobContext(
            "j_pr43_134",
            "export",
            {
                "export_type": "golden_records",
                "format": "parquet",
                "destination_path": "pr43_134.parquet",
                "columns": ["city", "state"],
            },
            temp_project_store,
            threading.Event(),
        )
    )
    chk = duckdb.connect()
    try:
        rows = {
            r[0]: (r[1], r[2])
            for r in chk.execute(f"SELECT cluster_id, city, state FROM read_parquet('{out.as_posix()}')").fetchall()
        }
    finally:
        chk.close()
    assert rows["c_ma"] == ("Springfield", "MA")
    assert rows["c_il1"] == ("Springfield", "IL")


def test_clusters_threshold_sql_qmark_and_invalid_literal() -> None:
    """Verify intra_cluster_weights_cte_sql accepts '?' (non-interned) and rejects non-numeric strings."""
    sp_info = (
        ["unique_id_l", "unique_id_r", "match_weight"],
        '"scored_pairs"',
        "CAST(s.unique_id_l AS VARCHAR)",
        "CAST(s.unique_id_r AS VARCHAR)",
    )
    sql = intra_cluster_weights_cte_sql(sp_info, " ? ")
    assert " >= ? AND " in sql

    with pytest.raises(ValueError, match="threshold_sql must be"):
        intra_cluster_weights_cte_sql(sp_info, "not_a_number")


def test_survivorship_unprefixed_no_link_mode_and_chunk_nan_guard(
    temp_project_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unprefixed fallback when link_mode is absent and allow_nan=False guard in _resolve_golden_chunk."""
    from fused_engine.export import survivorship as surv_mod

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR, city VARCHAR)")
    con.execute("INSERT INTO src_a VALUES ('1', 'Alice', 'Manila')")
    con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
    con.execute("INSERT INTO clusters VALUES ('c1', '1')")
    temp_project_store.write_config({})

    prev = preview_golden_records(con, temp_project_store, SurvivorshipConfig(enabled=True), limit=5)
    assert prev["preview"][0]["golden_record"] == {"name": "Alice", "city": "Manila"}

    con.execute("CREATE OR REPLACE TEMP TABLE _gwork_nan (__cid VARCHAR, name VARCHAR)")
    con.execute("ALTER TABLE _gwork_nan ADD COLUMN __cid_rk BIGINT DEFAULT 1")
    con.execute("INSERT INTO _gwork_nan VALUES ('c1', 'Alice', 1), ('c1', 'Bob', 1)")
    monkeypatch.setattr(
        surv_mod,
        "resolve_cluster_golden_record",
        lambda *_a, **_kw: ({"name": "Alice"}, [{"column": "score", "chosen": float("nan")}]),
    )
    with pytest.raises(ValueError, match="Out of range float"):
        surv_mod._resolve_golden_chunk(
            con, "_gwork_nan", ["name"], ["name"], "unique_id", SurvivorshipConfig(enabled=True), {}, 1, 1, True
        )


def test_imputation_hard_link_contraction_and_gibbs_boundaries(temp_project_store: Any) -> None:
    """Verify hard-link union/contraction, _gibbs_choose_cluster exact logits, m_sn<=1, and SQL/Gibbs hybrid."""
    from fused_engine.export import imputation as imp_mod

    assert imp_mod._union_hard_link_groups([]) == []
    assert imp_mod._union_hard_link_groups([("a", "d", 1.0), ("b", "c", 1.0)]) == [["a", "d"], ["b", "c"]]
    assert imp_mod._union_hard_link_groups([("d", "c", 1.0), ("c", "b", 1.0), ("b", "a", 1.0), ("a", "d", 1.0)]) == [
        ["a", "b", "c", "d"]
    ]
    assert imp_mod._union_hard_link_groups([("e", "f", 1.0 - 1e-12), ("f", "g", 1.0 - 2e-12)]) == [["e", "f"], ["g"]]

    super_nodes, adj_w, adj_cnt = imp_mod._contract_hard_links(
        [("a", "b", 1.0), ("a", "b", 0.5), ("a", "c", 0.8), ("b", "c", 0.9), ("b", "c", 0.0)]
    )
    assert super_nodes == [["a", "b"], ["c"]]
    assert adj_cnt[0][1] == 3
    assert adj_cnt[1][0] == 3
    assert adj_w[0][1] == pytest.approx(math.log(4.0) + math.log(9.0) + math.log(1e-12 / (1.0 - 1e-12)))

    class _FixedRng(random.Random):
        def __init__(self, r: float) -> None:
            super().__init__(0)
            self._r = r

        def random(self) -> float:
            return self._r

    w0 = -2.0
    adj_w_c: list[dict[int, float]] = [{1: 3.0}, {0: 3.0}, {}, {}]
    adj_c_c: list[dict[int, int]] = [{1: 2}, {0: 2}, {}, {}]
    cid_c = [0, 1, 2, 3]
    csz_c = {1: 2, 2: 1, 3: 1}
    # Expected logits: c=1 -> 3.0 + (2*2-2)*(-2) + ln(2) = -1+ln(2); sz=1 -> 2*1*(-2)+ln(1)+ln(2) = -4+ln(2); new -> 0
    w_c1 = math.exp(-1.0 + math.log(2.0))
    w_sz = math.exp(-4.0 + math.log(2.0))
    w_tot = w_c1 + w_sz + 1.0
    assert imp_mod._gibbs_choose_cluster(0, [2, 1, 1, 1], adj_w_c, adj_c_c, cid_c, csz_c, w0, _FixedRng(0.0)) == (
        "c",
        1,
    )
    assert imp_mod._gibbs_choose_cluster(
        0, [2, 1, 1, 1], adj_w_c, adj_c_c, cid_c, csz_c, w0, _FixedRng((w_c1 + 0.5 * w_sz) / w_tot)
    ) == ("sz", [2, 3])
    assert imp_mod._gibbs_choose_cluster(0, [2, 1, 1, 1], adj_w_c, adj_c_c, cid_c, csz_c, w0, _FixedRng(0.999)) == (
        "new",
        -1,
    )
    assert imp_mod._gibbs_choose_cluster(0, [2, 1, 1, 1], adj_w_c, adj_c_c, cid_c, csz_c, w0, _FixedRng(1.0001)) == (
        "new",
        -1,
    )

    assert imp_mod._gibbs_sample_component_partition([("a", "b", 1.0), ("b", "c", 1.0), ("a", "c", 0.5)], 1, "a") == [
        ("a", "a"),
        ("b", "a"),
        ("c", "a"),
    ]
    assert imp_mod._gibbs_sample_component_partition([("a", "a", 0.5)], 1, "a") == []
    multi = [("u1", "u2", 0.99), ("u3", "u4", 0.99), ("u2", "u3", 0.001)]
    part = imp_mod._gibbs_sample_component_partition(multi, 7, "u1")
    assert dict(part) == {"u1": "u1", "u2": "u1", "u3": "u3", "u4": "u3"}

    # End-to-end hybrid >=3 component (hard link + soft link) exercises DuckDB Gibbs insertion path
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE clusters AS SELECT 'c' || i::VARCHAR AS cluster_id, 'u' || i::VARCHAR AS unique_id, 'N' || i::VARCHAR AS name FROM range(1, 5) t(i)"
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('u1', 'u2', 1.0), ('u2', 'u3', 0.99), ('u3', 'u4', 0.01)"
    )
    out = run_export_job(
        JobContext(
            "j_mi_hyb",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_hyb.parquet",
                "mi_imputations": 3,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    assert con.execute(f"SELECT COUNT(*) FROM read_parquet('{out.as_posix()}')").fetchone() == (12,)


def test_imputation_rubin_safe_sq_limit_and_sidecar_strict_json(temp_project_store: Any) -> None:
    """Verify _SAFE_SQ_LIMIT thresholds, zero-between df, underflow b_var==0, and _write_rubin_pooled_sidecar guards."""
    from fused_engine.export import imputation as imp_mod

    r_zt = pool_rubin_rules([2.0, 2.0], [0.0, 0.0], df_com=10.0)
    assert r_zt["df"] == pytest.approx((11.0 / 13.0) * 10.0, rel=1e-12)

    r_under = pool_rubin_rules([0.0, 1e-200], [0.0, 0.0])
    assert r_under["b_var"] == 0.0
    assert r_under["r_m"] == 0.0
    assert r_under["df"] is None

    r_lim_lo = pool_rubin_rules([-9.4e153, 9.4e153], [0.0, 0.0])
    assert r_lim_lo["b_var"] is not None
    assert math.isfinite(r_lim_lo["b_var"])
    r_lim_hi = pool_rubin_rules([-9.6e153, 9.6e153], [0.0, 0.0])
    assert r_lim_hi["b_var"] is None
    assert r_lim_hi["t_var"] is None

    r_rm_lo = pool_rubin_rules([-7e153, 7e153], [4.0, 4.0])
    assert r_rm_lo["r_m"] is not None
    assert math.isfinite(r_rm_lo["r_m"])
    r_rm_hi = pool_rubin_rules([-8e153, 8e153], [4.0, 4.0])
    assert r_rm_hi["r_m"] is None

    dest = temp_project_store.project_dir / "exports" / "sidecar_test.parquet"
    sidecar = imp_mod._write_rubin_pooled_sidecar(dest, {"ok": 1.0})
    assert "\n  " in sidecar.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Out of range float"):
        imp_mod._write_rubin_pooled_sidecar(dest, {"bad": float("nan")})


def test_survivorship_rules_json_safe_ranking_and_pinned_overrides() -> None:
    """Verify _json_safe inf/-inf, sorted tie-keys, LShift/Pow ranking, multi-pin hits, and tuple_freqs tie-breaks."""
    from fused_engine.export import survivorship_rules as sr_mod

    cfg_audit = SurvivorshipConfig(enabled=True, default_strategy="medoid", conflict_audit=True)
    _, conflicts = resolve_cluster_golden_record(
        [{"v": float("inf")}, {"v": float("-inf")}, {"v": float("nan")}], ("v",), cfg_audit
    )
    assert conflicts[0]["candidates"] == ["-Infinity", "Infinity", "NaN"]
    assert json.dumps(conflicts, allow_nan=False)

    d_tie_a = [{"d": {"b": 1, "a": 2}}, {"d": {"a": 3, "b": 0}}]
    assert resolve_cluster_golden_record(d_tie_a, ("d",), cfg_audit)[0]["d"] == {"a": 2, "b": 1}
    assert resolve_cluster_golden_record(list(reversed(d_tie_a)), ("d",), cfg_audit)[0]["d"] == {"a": 2, "b": 1}

    # LShift vs Mul (prod=36, agr=2 -> 144 > 126 vs 36*2=72 < 126) and LShift vs Pow (prod=16, agr=2 -> 64 < 75 vs 16**2=256 > 1)
    recs_mul: list[Mapping[str, str | None]] = [
        *[{"a": "m1", "b": "m2", "c": None} for _ in range(5)],
        *[{"a": "f1", "b": f"ub{i}", "c": f"uc{i}"} for i in range(5)],
        *[{"a": f"ua{i}", "b": "f2", "c": f"vc{i}"} for i in range(6)],
        *[{"a": f"wa{i}", "b": f"wb{i}", "c": "f3"} for i in range(2)],
    ]
    assert resolve_golden_record_fd_mpd(
        recs_mul, ("a", "b", "c"), valid_fd_tuples=[("f1", "f2", "f3"), ("m1", "m2", "f3")]
    ) == {"a": "m1", "b": "m2", "c": "f3"}

    recs_pow: list[Mapping[str, str | None]] = [
        *[{"a": "m1", "b": "m2", "c": None} for _ in range(3)],
        *[{"a": "f1", "b": f"ub{i}", "c": f"uc{i}"} for i in range(4)],
        *[{"a": f"ua{i}", "b": "f2", "c": f"vc{i}"} for i in range(4)],
        *[{"a": f"wa{i}", "b": f"wb{i}", "c": "f3"} for i in range(2)],
    ]
    assert resolve_golden_record_fd_mpd(
        recs_pow, ("a", "b", "c"), valid_fd_tuples=[("m1", "m2", "z"), ("f1", "f2", "f3")]
    ) == {"a": "f1", "b": "f2", "c": "f3"}

    # 2 pinned columns + unrelated pinned column + tuple_freqs tie-breaking
    pin_a = "".join(["A", "_2"])
    pin_b = "".join(["B", "_2"])
    recs_pin = [
        {"source_dataset": "low", "a": "A_1", "b": "B_1", "email": "old@x.com"},
        {"source_dataset": "low", "a": "A_1", "b": "B_1", "email": "old@x.com"},
        {"source_dataset": "high", "a": pin_a, "b": pin_b, "email": "new@x.com"},
    ]
    cfg_pin = SurvivorshipConfig(
        enabled=True,
        default_strategy="medoid",
        source_priority=["high", "low"],
        column_strategies={"a": "source_priority", "b": "source_priority", "email": "most_recent"},
    )
    fd_idx = sr_mod._FDGroupIndex(
        [("A_2", "B_1"), ("A_2", "B_2"), ("A_1", "B_1")], 2, tuple_freqs={("A_2", "B_2"): 1, ("A_2", "B_1"): 99}
    )
    g_pin, _ = resolve_cluster_golden_record(recs_pin, ("a", "b", "email"), cfg_pin, {("a", "b"): fd_idx})
    assert g_pin == {"a": "A_2", "b": "B_2", "email": "new@x.com"}

    # Clean medoid fast-path preserved when pinned_overrides only touches columns outside the FD group
    cfg_other_pin = SurvivorshipConfig(
        enabled=True, default_strategy="medoid", column_strategies={"email": "most_recent"}
    )
    g_other, _ = resolve_cluster_golden_record(
        [{"a": "A_1", "b": "B_1", "email": "1"}, {"a": "A_1", "b": "B_1", "email": "2"}],
        ("a", "b", "email"),
        cfg_other_pin,
        {("a", "b"): sr_mod._FDGroupIndex([("A_1", "B_1")], 2)},
    )
    assert g_other == {"a": "A_1", "b": "B_1", "email": "2"}

    # tuple_freqs breaks exact support/agreement ties (3 > 2 > 0)
    idx_tf = sr_mod._FDGroupIndex(
        [("x", "t_zero"), ("x", "t_two"), ("x", "t_three")], 2, tuple_freqs={("x", "t_two"): 2, ("x", "t_three"): 3}
    )
    assert sr_mod._resolve_fd_group_indexed([{"a": "x", "b": None}], ("a", "b"), idx_tf) == {"a": "x", "b": "t_three"}
    idx_tf_one = sr_mod._FDGroupIndex([("x", "t_zero"), ("x", "t_one")], 2, tuple_freqs={("x", "t_one"): 1})
    assert sr_mod._resolve_fd_group_indexed([{"a": "x", "b": None}], ("a", "b"), idx_tf_one) == {"a": "x", "b": "t_one"}


def test_survivorship_rules_overlapping_propagation_fallback_and_scale(temp_project_store: Any) -> None:
    """Verify multi-hop propagation, disjoint components, max_solutions cap, empty-intersection fallback, and SQL batch shared dep."""
    from fused_engine.export import survivorship_rules as sr_mod

    # 1. 3-hop chain where middle/tail groups have 0 initial hits + disjoint group ("x", "y")
    fds_3hop: dict[tuple[str, ...], list[tuple[Any, ...]]] = {
        ("a", "b"): [("A1", "B1"), ("A2", "B2")],
        ("b", "c"): [("B1", "C1"), ("B2", "C2")],
        ("c", "d"): [("C1", "D1"), ("C2", "D2")],
        ("x", "y"): [("X1", "Y1")],
    }
    cfg_3 = SurvivorshipConfig(enabled=True, default_strategy="fd_mpd")
    g_3, _ = resolve_cluster_golden_record(
        [{"a": "A1", "b": None, "c": None, "d": None, "x": "X1", "y": "Y1"}],
        ("a", "b", "c", "d", "x", "y"),
        cfg_3,
        valid_fd_by_group=fds_3hop,
    )
    assert g_3 == {"a": "A1", "b": "B1", "c": "C1", "d": "D1", "x": "X1", "y": "Y1"}

    # 2. Empty initial hits -> global_min (at index 1) fallback resolves overlapping chain
    fds_gmin: dict[tuple[str, ...], list[tuple[Any, ...]]] = {
        ("a", "b"): [("A1", "B1"), ("A0", "B0")],
        ("b", "c"): [("B0", "C0"), ("B1", "C1")],
    }
    g_gmin, _ = resolve_cluster_golden_record(
        [{"a": None, "b": None, "c": None}], ("a", "b", "c"), cfg_3, valid_fd_by_group=fds_gmin
    )
    assert g_gmin == {"a": "A0", "b": "B0", "c": "C0"}

    # 3. Contradictory overlapping FD tables -> sequential locked fallback (both list and _FDGroupIndex)
    fds_contra_list: dict[tuple[str, ...], list[tuple[Any, ...]]] = {
        ("a", "b"): [("A1", "B1")],
        ("b", "c"): [("B9", "C9")],
    }
    g_cl, _ = resolve_cluster_golden_record(
        [{"a": "A1", "b": "B1", "c": "C9"}], ("a", "b", "c"), cfg_3, valid_fd_by_group=fds_contra_list
    )
    assert g_cl == {"a": "A1", "b": "B1", "c": "C9"}

    fds_contra_idx: dict[tuple[str, ...], Sequence[tuple[Any, ...]] | sr_mod._FDGroupIndex] = {
        ("a", "b"): sr_mod._FDGroupIndex([("A1", "B1")], 2),
        ("b", "c"): sr_mod._FDGroupIndex([("B9", "C9")], 2),
    }
    g_ci, _ = resolve_cluster_golden_record(
        [{"a": "A1", "b": "B1", "c": "C9"}], ("a", "b", "c"), cfg_3, valid_fd_by_group=fds_contra_idx
    )
    assert g_ci == {"a": "A1", "b": "B1", "c": "C9"}

    # 4. >4,096 joint solutions cap in _join_fd_assignments completes cleanly
    fds_big: dict[tuple[str, ...], list[tuple[Any, ...]]] = {
        ("a", "b"): [(f"A{i:02d}", "B0") for i in range(70)],
        ("b", "c"): [("B0", f"C{j:02d}") for j in range(70)],
    }
    g_big, _ = resolve_cluster_golden_record(
        [{"a": None, "b": "B0", "c": None}], ("a", "b", "c"), cfg_3, valid_fd_by_group=fds_big
    )
    assert g_big["b"] == "B0"

    # 5. End-to-end DuckDB SQL batch loading with 3-hop chain + shared dependent column (col_idx > 0)
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        """
        CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, a VARCHAR, b VARCHAR, c VARCHAR, d VARCHAR, k VARCHAR);
        INSERT INTO clusters VALUES
            ('c_target', 'u1', 'A1', NULL, NULL, NULL, NULL),
            ('c_ref1',   'u2', 'A1', 'B1', 'C1', 'D1', 'K1'),
            ('c_ref2',   'u3', 'A2', 'B2', 'C2', 'D2', 'K1'),
            ('c_ref3',   'u4', 'A2', 'B2', 'C2', 'D2', 'K2');
        """
    )
    surv_sql = SurvivorshipConfig(
        enabled=True, default_strategy="fd_mpd", fd_groups=[["a", "b"], ["b", "c"], ["c", "d"], ["k", "d"]]
    )
    prev = preview_golden_records(con, temp_project_store, surv_sql, limit=1)
    assert prev["preview"][0]["golden_record"] == {"a": "A1", "b": "B1", "c": "C1", "d": "D1", "k": "K1"}


def test_imputation_gibbs_contract_logits_and_singletons() -> None:
    """Verify hard-link boundary, asymmetric soft edges, Gibbs logits for su_n=3/csz=2, overflow guard, and singleton filtering."""
    from fused_engine.export import imputation as imp_mod

    sn_exact, adj_w_ex, _ = imp_mod._contract_hard_links(
        [("c", "a", 0.8), ("a", "b", imp_mod._HARD_LINK_PROB), ("x", "y", 1.0)]
    )
    assert sn_exact == [["a", "b"], ["c"], ["x", "y"]]
    assert all(i not in adj_w_ex[i] for i in range(len(sn_exact)))
    assert adj_w_ex[1][0] == pytest.approx(math.log(0.8 / 0.2))

    class _FixedRng(random.Random):
        def __init__(self, r: float) -> None:
            super().__init__(0)
            self._r = r

        def random(self) -> float:
            return self._r

    # su_n=3, csz=2 -> tests su_n*csz != su_n**csz and non-trivial log(csz), log(len(clist))
    w0 = -2.0
    adj_w: list[dict[int, float]] = [{1: 5.0}, {0: 5.0}, {}, {}]
    adj_c: list[dict[int, int]] = [{1: 2}, {0: 2}, {}, {}]
    cid = [0, 1, 2, 3]
    csz = {1: 2, 2: 2, 3: 2}
    # c=1: 5.0 + (3*2 - 2)*(-2) + ln(2) = -3 + ln(2); sz=2: 3*2*(-2) + ln(2) + ln(2) = -12 + 2*ln(2); new: 0
    wc = math.exp(-3.0 + math.log(2.0))
    ws = math.exp(-12.0 + 2.0 * math.log(2.0))
    wtot = wc + ws + 1.0
    assert imp_mod._gibbs_choose_cluster(
        0, [3, 2, 2, 2], adj_w, adj_c, cid, csz, w0, _FixedRng((wc + 0.1 * ws) / wtot)
    ) == ("sz", [2, 3])
    assert imp_mod._gibbs_choose_cluster(
        0, [3, 2, 2, 2], adj_w, adj_c, cid, csz, w0, _FixedRng((wc + 1.5 * ws) / wtot)
    ) == ("new", -1)
    # Positive m_log (m_log=500.0) would OverflowError if exp(x + m_log) were used instead of exp(x - m_log)
    assert imp_mod._gibbs_choose_cluster(
        0, [1, 1], [{1: 500.0}, {0: 500.0}], [{1: 1}, {0: 1}], [0, 1], {1: 1}, -1.0, _FixedRng(0.0)
    ) == ("c", 1)

    assert imp_mod._gibbs_sample_component_partition([("a", "b", 1.0)], 1, "a") == [("a", "a"), ("b", "a")]
    assert imp_mod._gibbs_sample_component_partition([("u1", "u2", 0.001), ("u2", "u3", 0.001)], 7, "u1") == []


def test_imputation_mi_estimands_k2_seed0_and_model_version(temp_project_store: Any) -> None:
    """Verify k==2 estimand boundary, seed=0 non-degenerate imputations, source_dataset projection, and mv fallback_any=False."""
    from fused_engine.export import imputation as imp_mod

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TEMP TABLE comp_k2 (node VARCHAR, root VARCHAR); INSERT INTO comp_k2 VALUES ('u1', 'u1'), ('u2', 'u1')"
    )
    dup_r, dup_v, m_sz, sz_v, k = imp_mod._mi_imputation_estimands_sql(con, "comp_k2", 3)
    assert k == 2
    assert m_sz == pytest.approx(1.5)
    assert dup_r == pytest.approx(1.0 / 3.0)
    assert sz_v == pytest.approx(0.25)
    assert dup_v == pytest.approx(0.25 / (1.5**4))

    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR, name VARCHAR)"
    )
    con.execute("INSERT INTO clusters VALUES ('c1', 'u1', 'SRC_A', 'Alice'), ('c2', 'u2', 'SRC_B', 'Alicia')")
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)"
    )
    con.execute("INSERT INTO scored_pairs VALUES ('SRC_A', 'u1', 'SRC_B', 'u2', 0.5)")
    cfg = temp_project_store.read_config()
    cfg["seed"] = 0
    cfg["sources"] = [{"name": "src_a"}, {"name": "src_b"}]
    temp_project_store.write_config(cfg)

    out_s0 = run_export_job(
        JobContext(
            "j_mi_s0_k2",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_s0_k2.parquet",
                "mi_imputations": 8,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    by_imp = con.execute(
        f"SELECT imputation_id, COUNT(DISTINCT cluster_id), MIN(source_dataset) FROM read_parquet('{out_s0.as_posix()}') GROUP BY 1 ORDER BY 1"
    ).fetchall()
    assert len({r[1] for r in by_imp}) == 2
    assert all(r[2] == "SRC_A" for r in by_imp)
    pooled_s0 = json.loads(out_s0.with_name(f"{out_s0.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled_s0["mean_cluster_size"]["df"] is not None

    # Explicit model_version="v0002" must NOT fall back to v0001 parquet (q_bar==0.0), while raw_mv=None uses v0001 parquet (q_bar==0.5)
    con.execute("DROP TABLE scored_pairs")
    pq_v1 = temp_project_store.project_dir / "pairs" / "bh1" / "scored" / "v0001" / "scored.parquet"
    pq_v1.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY (SELECT 'SRC_A' AS source_dataset_l, 'u1' AS unique_id_l, 'SRC_B' AS source_dataset_r, 'u2' AS unique_id_r, 1.0::DOUBLE AS match_probability) TO '{pq_v1.as_posix()}' (FORMAT PARQUET)"
    )
    con.execute("CREATE TABLE clusters_v0002 AS SELECT cluster_id, unique_id FROM clusters")
    out_mv = run_export_job(
        JobContext(
            "j_mi_mv2",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_mv2.parquet",
                "model_version": "v0002",
                "mi_imputations": 2,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    pooled_mv = json.loads(out_mv.with_name(f"{out_mv.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled_mv["duplicate_rate"]["q_bar"] == 0.0

    con.execute("DROP TABLE clusters_v0002")
    out_fb = run_export_job(
        JobContext(
            "j_mi_fb",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_fb.parquet",
                "mi_imputations": 2,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    pooled_fb = json.loads(out_fb.with_name(f"{out_fb.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled_fb["duplicate_rate"]["q_bar"] == 0.5


def test_survivorship_rules_medoid_ties_freeze_and_missing_col() -> None:
    """Verify _json_safe scalars, mixed-type _freeze_hashable, medoid non_null/support ties, cnt=(1,1) vs (3,0), and missing override."""
    from fused_engine.export import survivorship_rules as sr_mod

    assert sr_mod._json_safe(float("inf")) == "Infinity"
    assert sr_mod._json_safe(float("-inf")) == "-Infinity"
    assert sr_mod._json_safe(float("nan")) == "NaN"
    assert isinstance(sr_mod._freeze_hashable({1: "x", "a": "y"}), tuple)
    assert isinstance(sr_mod._freeze_hashable({1, "a"}), tuple)

    # non_null tie-break overrides better support (-3, 0) vs (-2, -2) when agree ties at 2 == 2
    recs_nn: list[Mapping[str, Any]] = [
        {"a": "x", "b": None},
        {"a": "x", "b": "u1"},
        {"a": "x", "b": "u2"},
        {"a": "y", "b": "z"},
        {"a": "y", "b": "z"},
        {"a": "w", "b": "z"},
        {"a": "v", "b": "y"},
    ]
    assert resolve_golden_record_fd_mpd(recs_nn, ("a", "b")) == {"a": "y", "b": "z"}

    # support.append(0) vs -1 when agree=1 and non_null=2 tie
    recs_sup: list[Mapping[str, Any]] = [
        {"a": "x", "b": None, "c": "u1"},
        {"a": "x", "b": None, "c": None},
        {"a": "y", "b": "u2", "c": None},
        {"a": "y", "b": None, "c": None},
    ]
    assert sr_mod._select_medoid(
        recs_sup, ("a", "b", "c"), sr_mod._column_value_counts(recs_sup, ("a", "b", "c"))[0]
    ) == {"a": "y", "b": "u2", "c": None}

    # cnt=(1, 1) -> (1+1)*(1+1)=4 == (3+1)*(0+1)=4 (tie broken alphabetically to "a_low"), vs +=2 giving 9 > 7
    recs_cnt = [
        {"a": "a_low", "b": "u1"},
        {"a": "a_low", "b": "u2"},
        {"a": "a_low", "b": "u3"},
        {"a": "b_high", "b": "b_high"},
        {"a": "m1", "b": "m2"},
        {"a": "m1", "b": "m2"},
    ]
    assert resolve_golden_record_fd_mpd(
        recs_cnt, ("a", "b"), valid_fd_tuples=[("b_high", "b_high"), ("a_low", "z_zero")]
    ) == {"a": "a_low", "b": "z_zero"}

    # Non-interned medoid list value + tuple_freqs tie-breaks where alphabetic order opposes freq
    idx_tf = sr_mod._FDGroupIndex(
        [("x", "a_two"), ("x", "z_three")], 2, tuple_freqs={("x", "a_two"): 2, ("x", "z_three"): 3}
    )
    assert sr_mod._resolve_fd_group_indexed([{"a": "x", "b": None}], ("a", "b"), idx_tf) == {"a": "x", "b": "z_three"}
    idx_tf1 = sr_mod._FDGroupIndex([("x", "a_zero"), ("x", "z_one")], 2, tuple_freqs={("x", "z_one"): 1})
    assert sr_mod._resolve_fd_group_indexed([{"a": "x", "b": None}], ("a", "b"), idx_tf1) == {"a": "x", "b": "z_one"}
    assert resolve_golden_record_fd_mpd(
        [{"a": ["m", "1"], "b": None}], ("a", "b"), valid_fd_tuples=[(["m", "1"], "B1"), (["z"], "B2")]
    ) == {"a": ["m", "1"], "b": "B1"}

    with pytest.raises(ValueError, match="FD tuple length"):
        resolve_golden_record_fd_mpd([{"a": "1", "b": None}], ("a", "b"), valid_fd_tuples=[("1", "2", "3")])

    assert sr_mod._resolve_column_strategy_value([{"v": "first"}, {"v": "last"}], "v", "aaa_other", [], "m") == "last"
    assert sr_mod._resolve_column_strategy_value([{"v": "first"}, {"v": "last"}], "v", "zzz_other", [], "m") == "last"

    cfg_miss = SurvivorshipConfig(enabled=True, column_strategies={"missing_col": "source_priority"})
    assert resolve_cluster_golden_record([{"a": "1"}], ("a",), cfg_miss)[0] == {"a": "1"}


def test_survivorship_rules_dead_end_chain_join_cap_and_reverse_sql(temp_project_store: Any) -> None:
    """Verify dead-end 3-hop propagation, component ordering, freq_sum ops, 4096 cap, and reverse-order SQL FD loop."""
    from fused_engine.export import survivorship_rules as sr_mod

    # Dead-end ("A1", "B1") fails sequential fallback; full propagation picks ("A1", "B2", "C2", "D2") + disjoint ("X1", "Y1")
    fds_dead: dict[tuple[str, ...], list[tuple[Any, ...]]] = {
        ("a", "b"): [("A1", "B1"), ("A1", "B2")],
        ("b", "c"): [("B2", "C2")],
        ("c", "d"): [("C2", "D2")],
        ("x", "y"): [("X1", "Y1")],
    }
    cfg = SurvivorshipConfig(enabled=True, default_strategy="fd_mpd")
    g_dead, _ = resolve_cluster_golden_record(
        [{"a": "A1", "b": None, "c": None, "d": None, "x": "X1", "y": None}],
        ("a", "b", "c", "d", "x", "y"),
        cfg,
        valid_fd_by_group=fds_dead,
    )
    assert g_dead == {"a": "A1", "b": "B2", "c": "C2", "d": "D2", "x": "X1", "y": "Y1"}

    # Disjoint missing-hit group + subset overlap ("a","b") vs ("a","b","c")
    fds_sub: dict[tuple[str, ...], list[tuple[Any, ...]]] = {
        ("a", "b"): [("A1", "B2")],
        ("a", "b", "c"): [("A1", "B2", "C2"), ("A1", "B1", "C1")],
        ("x", "y"): [("X1", "Y1")],
    }
    g_sub, _ = resolve_cluster_golden_record(
        [{"a": "A1", "b": None, "c": None, "x": None, "y": None}],
        ("a", "b", "c", "x", "y"),
        cfg,
        valid_fd_by_group=fds_sub,
    )
    assert g_sub == {"a": "A1", "b": "B2", "c": "C2", "x": "X1", "y": "Y1"}

    # _order_component_groups ordering + empty hit skipped first
    dummy = sr_mod._FDGroupIndex([], 2)
    assert sr_mod._order_component_groups(
        [(c, dummy) for c in (("a", "b"), ("c", "d"), ("b", "c"))], [{0}, set(), {0}]
    ) == [0, 2, 1]

    # Overlapping pin_f + freq_sum '+' vs bitwise/mul/sub: (3+3=6) > (4+1=5)
    idx_ab = sr_mod._FDGroupIndex([("A1", "B1"), ("A2", "B2")], 2, tuple_freqs={("A1", "B1"): 3, ("A2", "B2"): 4})
    idx_bc = sr_mod._FDGroupIndex([("B1", "C1"), ("B2", "C2")], 2, tuple_freqs={("B1", "C1"): 3, ("B2", "C2"): 1})
    g_freq, _ = resolve_cluster_golden_record(
        [{"a": None, "b": None, "c": None}],
        ("a", "b", "c"),
        cfg,
        valid_fd_by_group={("a", "b"): idx_ab, ("b", "c"): idx_bc},
    )
    assert g_freq == {"a": "A1", "b": "B1", "c": "C1"}

    cfg_ov = SurvivorshipConfig(
        enabled=True,
        default_strategy="medoid",
        source_priority=["hi", "lo"],
        column_strategies={"a": "source_priority"},
    )
    g_pin_ov, _ = resolve_cluster_golden_record(
        [
            {"source_dataset": "lo", "a": "A1", "b": "B1", "c": "C1"},
            {"source_dataset": "hi", "a": "A2", "b": "B2", "c": "C2"},
        ],
        ("a", "b", "c"),
        cfg_ov,
        valid_fd_by_group={("a", "b"): idx_ab, ("b", "c"): idx_bc},
    )
    assert g_pin_ov == {"a": "A2", "b": "B2", "c": "C2"}

    # _join_fd_assignments cap at 2 and default 4096
    plan_cap: list[Any] = [
        (
            ("a", "b"),
            (),
            ((0, "a"), (1, "b")),
            {(): [(("A" + str(i), "B0"), ("A" + str(i), "B0"), 1) for i in range(65)]},
        ),
        (
            ("b", "c"),
            ("b",),
            ((1, "c"),),
            {("B0",): [(("B0", "C" + str(j)), ("B0", "C" + str(j)), 1) for j in range(64)]},
        ),
    ]
    out_2: list[tuple[dict[str, Any], int]] = []
    sr_mod._join_fd_assignments(0, {}, 0, plan_cap, out_2, max_solutions=2)
    assert len(out_2) == 2
    out_4096: list[tuple[dict[str, Any], int]] = []
    sr_mod._join_fd_assignments(0, {}, 0, plan_cap, out_4096)
    assert len(out_4096) == 4096

    # _merge_fd_batch_rows frequency update and shared discovery
    g_map: dict[tuple[Any, ...], tuple[tuple[Any, ...], int]] = {}
    disc: dict[str, dict[Any, Any]] = {"a": {}}
    assert sr_mod._merge_fd_batch_rows(
        ("a", "b"), [(("A1", "B1"), 2), (("A1", "B1"), 5), (("A1", "B1"), 3)], g_map, {"a"}, disc
    )
    assert g_map[("A1", "B1")][1] == 5
    assert disc["a"] == {"A1": "A1"}

    # Reverse-topological 4-group FD chain in DuckDB requires all len(fd_tables)-1 iterations
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        """
        CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, a VARCHAR, b VARCHAR, c VARCHAR, d VARCHAR, k VARCHAR);
        INSERT INTO clusters VALUES
            ('c_target', 'u1', 'A1', NULL, NULL, NULL, NULL),
            ('c_ref1',   'u2', 'A1', 'B1', 'C1', 'D1', 'K1'),
            ('c_ref2',   'u3', 'A2', 'B2', 'C2', 'D2', 'K2');
        """
    )
    surv_rev = SurvivorshipConfig(
        enabled=True,
        default_strategy="fd_mpd",
        fd_groups=[[], ["missing", "a"], ["a", "a"], ["k", "d"], ["c", "d"], ["b", "c"], ["a", "b"], ["a", "b"]],
    )
    prev_rev = preview_golden_records(con, temp_project_store, surv_rev, limit=1)
    assert prev_rev["preview"][0]["golden_record"] == {"a": "A1", "b": "B1", "c": "C1", "d": "D1", "k": "K1"}


def test_survivorship_rules_counts_nonnull_identity_and_group_kills() -> None:
    """Kill survivorship_rules.py mutants in +=2, not non_null, is fk, 260-col !=, strategy is, not cnts, _group_overlapping_fds, _apply_shared_hit_vals, and _order_component_groups."""
    from fused_engine.export import survivorship_rules as sr_mod

    # 1. counts += 1 vs += 2 with clear medoid ('m1','m2','m3')
    recs_cnt = [
        {"a": "m1", "b": "m2", "c": "m3"},
        {"a": "m1", "b": "m2", "c": "m3"},
        {"a": "m1", "b": "m2", "c": "m3"},
        {"a": "a_low", "b": "u1", "c": "x1"},
        {"a": "a_low", "b": "u2", "c": "x2"},
        {"a": "a_low", "b": "u3", "c": "x3"},
        {"a": "b_high", "b": "b_high", "c": "x4"},
    ]
    assert resolve_golden_record_fd_mpd(
        recs_cnt, ("a", "b", "c"), valid_fd_tuples=[("b_high", "b_high", "x4"), ("a_low", "z_zero", "x4")]
    ) == {"a": "a_low", "b": "z_zero", "c": "x4"}

    # 2. -non_null vs not non_null when ("x", None) has higher column support [-3, 0] than ("y", "z") [-2, -2]
    recs_nn: list[Mapping[str, Any]] = [
        {"a": "x", "b": None},
        {"a": "x", "b": None},
        {"a": "x", "b": None},
        {"a": "y", "b": "z"},
        {"a": "y", "b": "z"},
    ]
    assert sr_mod._select_medoid(recs_nn, ("a", "b"), sr_mod._column_value_counts(recs_nn, ("a", "b"))[0]) == {
        "a": "y",
        "b": "z",
    }

    # 3. medoid_frozen[i] == fk vs is fk (non-interned int 1000)
    recs_id: list[Mapping[str, Any]] = [
        {"a": 999 + 1, "b": None, "c": "m"},
        {"a": 999 + 1, "b": None, "c": "m"},
        {"a": 999 + 1, "b": None, "c": "m"},
        {"a": 999 + 1, "b": None, "c": "m"},
        *[{"a": 1001, "b": f"u{i}", "c": f"z{i}"} for i in range(6)],
    ]
    assert resolve_golden_record_fd_mpd(
        recs_id, ("a", "b", "c"), valid_fd_tuples=[(1001 - 1, "B1", "Z"), (1001, "B2", "Z")]
    ) == {"a": 1000, "b": "B1", "c": "Z"}

    # 4. >256 columns != n_cols vs is not n_cols
    cols_260 = tuple(f"c{i}" for i in range(260))
    tup_260 = tuple("x" for _ in range(260))
    assert resolve_golden_record_fd_mpd(
        [dict(zip(cols_260, tup_260, strict=True))], cols_260, valid_fd_tuples=[tup_260]
    ) == dict(zip(cols_260, tup_260, strict=True))

    # 5. strategy is "most_frequent" & not cnts[col][fk]
    assert (
        sr_mod._resolve_column_strategy_value(
            [{"city": "Zebra"}, {"city": "Zebra"}, {"city": "Apple"}], "city", "".join(["most_", "frequent"]), [], None
        )
        == "Zebra"
    )

    # 6. _group_overlapping_fds visited[i] and & vs |/-/^
    assert len(sr_mod._group_overlapping_fds([(("a", "b"), [])])[0]) == 1
    assert len(sr_mod._group_overlapping_fds([(("a", "b"), []), (("c", "d"), [])])) == 2

    # 7. _apply_shared_hit_vals len(h) > before (>256 elements)
    big_fds = sr_mod._FDGroupIndex([(f"A{i}", f"B{i}") for i in range(261)], 2)
    h_big = set(range(260))
    assert sr_mod._apply_shared_hit_vals([(("a", "b"), big_fds)], [h_big], {"a": set()}) is False
    assert sr_mod._apply_shared_hit_vals([(("a", "b"), big_fds)], [h_big], {"a": {"A260"}}) is True

    # 8. _order_component_groups remaining[0] vs remaining[-1]
    dummy = sr_mod._FDGroupIndex([], 2)
    assert sr_mod._order_component_groups(
        [(c, dummy) for c in (("a", "b"), ("c", "d"), ("e", "f"))], [{0}, {0}, {0}]
    ) == [0, 1, 2]


def test_survivorship_rules_join_freq_fallback_and_sql_batch_kills(
    temp_project_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill survivorship_rules.py mutants in join freq/ops, fallback indices/rshift, repaired update, col_idx==0, and batch shared loop."""
    from fused_engine.export import survivorship_rules as sr_mod

    cfg = SurvivorshipConfig(enabled=True, default_strategy="fd_mpd")
    # 1. Missing tuple_freqs defaults to 0 (not -1): (0 + 2 == 1 + 1 -> A0 wins alphabetically)
    idx_ab0 = sr_mod._FDGroupIndex([("A0", "B0"), ("A1", "B1")], 2, tuple_freqs={("A1", "B1"): 1})
    idx_bc0 = sr_mod._FDGroupIndex([("B0", "C0"), ("B1", "C1")], 2, tuple_freqs={("B0", "C0"): 2, ("B1", "C1"): 1})
    assert resolve_cluster_golden_record(
        [{"a": None, "b": None, "c": None}], ("a", "b", "c"), cfg, {("a", "b"): idx_ab0, ("b", "c"): idx_bc0}
    )[0] == {"a": "A0", "b": "B0", "c": "C0"}

    # 2. freq_sum + freq vs <</**/& where alphabetical tie favors A0 (sum 5) but sum 6 picks A1
    idx_ab1 = sr_mod._FDGroupIndex([("A0", "B0"), ("A1", "B1")], 2, tuple_freqs={("A0", "B0"): 4, ("A1", "B1"): 3})
    idx_bc1 = sr_mod._FDGroupIndex([("B0", "C0"), ("B1", "C1")], 2, tuple_freqs={("B0", "C0"): 1, ("B1", "C1"): 3})
    assert resolve_cluster_golden_record(
        [
            {"a": "A9", "b": "B9", "c": "C9"},
            {"a": "A9", "b": "B9", "c": "C9"},
            {"a": None, "b": "B0", "c": None},
            {"a": None, "b": "B1", "c": None},
        ],
        ("a", "b", "c"),
        cfg,
        {("a", "b"): idx_ab1, ("b", "c"): idx_bc1},
    )[0] == {"a": "A1", "b": "B1", "c": "C1"}

    plan_sum: list[Any] = [(("a", "b"), (), ((0, "a"), (1, "b")), {(): [(("A1", "B1"), ("A1", "B1"), 3)]})]
    out_sum: list[tuple[dict[str, Any], int]] = []
    sr_mod._join_fd_assignments(0, {}, 0, plan_sum, out_sum)
    assert out_sum[0][1] == 3

    # 3. Empty indices[0] + non-empty indices[1], and 4-group chain global_min fallback (len-1 vs len>>1)
    with pytest.raises(ValueError, match="valid_fd_tuples must not be empty"):
        sr_mod._resolve_overlapping_fd_component(
            [{"a": "A1", "b": "B1", "c": "C1"}],
            [(("a", "b"), sr_mod._FDGroupIndex([], 2)), (("b", "c"), sr_mod._FDGroupIndex([("B1", "C1")], 2))],
            {},
        )
    g_4 = resolve_cluster_golden_record(
        [{"a": None, "b": None, "c": None, "d": None, "e": None}],
        ("a", "b", "c", "d", "e"),
        cfg,
        {
            ("a", "b"): [("A1", "B1")],
            ("b", "c"): [("B1", "C1")],
            ("c", "d"): [("C1", "D1")],
            ("d", "e"): [("D1", "E1")],
        },
    )[0]
    assert g_4 == {"a": "A1", "b": "B1", "c": "C1", "d": "D1", "e": "E1"}

    # 4. Contradictory FDs where input record differs from repaired value
    assert resolve_cluster_golden_record(
        [{"a": "A9", "b": "B9", "c": "C1"}],
        ("a", "b", "c"),
        cfg,
        {("a", "b"): [("A1", "B1")], ("b", "c"): [("B9", "C9")]},
    )[0] == {"a": "A1", "b": "B1", "c": "C9"}

    # 5. Overlapping FDs with default_strategy="source_priority" preserve repaired columns and report fd_mpd
    g_sp, conf_sp = resolve_cluster_golden_record(
        [
            {"source_dataset": "lo", "zip": "10001", "city": "New York", "state": "NY"},
            {"source_dataset": "lo", "zip": "10001", "city": "New York", "state": "NY"},
            {"source_dataset": "hi", "zip": "90210", "city": "Beverly Hills", "state": "CA"},
        ],
        ("zip", "city", "state"),
        SurvivorshipConfig(enabled=True, default_strategy="source_priority", source_priority=["hi", "lo"]),
        {("zip", "city"): [("10001", "New York")], ("city", "state"): [("New York", "NY")]},
    )
    assert g_sp == {"zip": "10001", "city": "New York", "state": "NY"}
    assert {c["column"]: c["strategy"] for c in conf_sp} == {"zip": "fd_mpd", "city": "fd_mpd", "state": "fd_mpd"}

    # 6. _fetch_fd_group_batch_rows col_idx==0 vs >0 QUALIFY + _load_batch_fd_indices reverse chain with target > global_min
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE fd_batch (a VARCHAR, b VARCHAR, c VARCHAR, d VARCHAR); "
        "INSERT INTO fd_batch VALUES ('Z9', NULL, NULL, NULL), ('A0', 'B0', 'C0', 'D0'), ('Z9', 'B1', 'C1', 'D1'), ('A2', 'B1', 'C0', 'D0'), ('A2', 'B1', 'C0', 'D0');"
    )
    with sr_mod._fd_temp_tables(
        con, "fd_batch", [["a", "b"], ["b", "c"], ["c", "d"]], frozenset({"a", "b", "c", "d"})
    ) as fd_tbls:
        ab_tbl = fd_tbls[("a", "b")][0]
        assert sr_mod._fetch_fd_group_batch_rows(con, ("a", "b"), ab_tbl, "fd_batch", "FALSE", {"b": {"B1": "B1"}}) == [
            (("A2", "B1"), 2)
        ]
        assert sr_mod._fetch_fd_group_batch_rows(con, ("a", "b"), ab_tbl, "fd_batch", "FALSE", {"a": {"Z9": "Z9"}}) == [
            (("Z9", "B1"), 1)
        ]
        # Reverse order: ("c", "d"), ("b", "c"), ("a", "b") so 3-group propagation is needed
        rev_tbls: dict[tuple[str, ...], tuple[str, tuple[Any, ...]]] = {
            k: fd_tbls[k] for k in (("c", "d"), ("b", "c"), ("a", "b"))
        }
        loaded = sr_mod._load_batch_fd_indices(con, rev_tbls, "fd_batch", "a = 'Z9'")
        assert ("C1", "D1") in loaded[("c", "d")].tuples

        # Disjoint groups must NOT enter shared propagation loop
        fetch_calls = 0
        orig_fetch = sr_mod._fetch_fd_group_batch_rows

        def _spy_fetch(*args: Any, **kwargs: Any) -> list[tuple[tuple[Any, ...], int]]:
            nonlocal fetch_calls
            fetch_calls += 1
            return orig_fetch(*args, **kwargs)

        monkeypatch.setattr(sr_mod, "_fetch_fd_group_batch_rows", _spy_fetch)
        disj_tbls: dict[tuple[str, ...], tuple[str, tuple[Any, ...]]] = {
            ("a", "b"): fd_tbls[("a", "b")],
            ("c", "d"): fd_tbls[("c", "d")],
        }
        sr_mod._load_batch_fd_indices(con, disj_tbls, "fd_batch", "a = 'Z9'")
        monkeypatch.undo()
        assert fetch_calls == 2
