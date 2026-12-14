"""Cross-run and cross-PYTHONHASHSEED determinism tests for NFR-R3."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest
import splink.comparison_library as cl

from fused_engine.api.deps import set_active_store
from fused_engine.profile.semantic import suggest_semantic_type
from fused_engine.schemas import ProjectCreateRequest
from fused_engine.splink_layer.charts import generate_unlinkables_chart
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.sqlutil import derive_table_sample_seed

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb
    from httpx import AsyncClient


def _run_with_hashseed(hashseed: str, code: str) -> dict[str, Any]:
    env = {**os.environ, "PYTHONHASHSEED": hashseed}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"Subprocess failed (rc={proc.returncode}):\n{proc.stderr}")
    return dict(json.loads(proc.stdout.strip().splitlines()[-1]))


_SEMANTIC_PROBE = """
import json
from fused_engine.profile.semantic import suggest_semantic_type

r1 = suggest_semantic_type("email_zip", dtype="VARCHAR")
r2 = suggest_semantic_type("zip_id", dtype="VARCHAR")
print(json.dumps({
    "r1": r1.model_dump(),
    "r2": r2.model_dump(),
}, sort_keys=True))
"""

_METRICS_PROBE = """
import json
import duckdb
from fused_engine.profile.metrics import profile_column_metrics_and_junk

con = duckdb.connect(":memory:")
placeholders = {f"ph_{i:02d}" for i in range(12)}
vals = [(f"ph_{i:02d}",) for i in reversed(range(12))]
con.execute("CREATE TABLE t (col VARCHAR)")
con.executemany("INSERT INTO t VALUES (?)", vals)
_, junk = profile_column_metrics_and_junk(con, "t", "col", placeholders=placeholders)
con.close()
print(json.dumps({
    "breakdown": junk.placeholder_breakdown,
    "keys": list(junk.placeholder_breakdown.keys()),
    "patterns": junk.detected_patterns,
}, sort_keys=False))
"""

_UNLINKABLES_PROBE = """
import json
import duckdb
import splink.comparison_library as cl
from fused_engine.splink_layer.charts import generate_unlinkables_chart
from fused_engine.splink_layer.predict import create_splink_linker

con = duckdb.connect(":memory:")
con.execute("CREATE TABLE src_a (unique_id INT, fn VARCHAR)")
con.execute("CREATE TABLE src_b (unique_id INT, fn VARCHAR)")
con.executemany("INSERT INTO src_a VALUES (?, ?)", [(i, f"Name_{i % 7}") for i in range(1, 31)])
con.executemany("INSERT INTO src_b VALUES (?, ?)", [(i, f"Name_{(i + 1) % 7}") for i in range(101, 131)])
linker = create_splink_linker(
    con,
    {"src_a": "src_a", "src_b": "src_b"},
    {"link_type": "link_only", "comparisons": [cl.ExactMatch("fn")]},
    validate_settings=False,
)
chart = generate_unlinkables_chart(linker, max_rows=20, seed=77)
con.close()
print(json.dumps(chart, sort_keys=True))
"""

_ROUTER_PROBE = """
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import pyarrow as pa
import pyarrow.parquet as pq
from fused_engine.api.deps import set_active_store
from fused_engine.api.routers.outputs_clusters import get_cluster_detail
from fused_engine.api.routers.predict import preview_scored_pairs
from fused_engine.api.routers.review_oracle import auto_label_round
from fused_engine.api.routers.review_rounds import create_review_round
from fused_engine.api.routers.review_tickets import get_tool_page, issue_tool_ticket
from fused_engine.schemas import ReviewRoundCreateRequest
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore
from sqlalchemy import select

REVERSE = __REVERSE_FLAG__

with tempfile.TemporaryDirectory() as tmp:
    pdir = Path(tmp) / "proj"
    st = ProjectStore.open_project(pdir, project_name="RouterProbe")
    set_active_store(st)
    try:
        st.write_config({
            **st.read_config(),
            "link_mode": "link_and_dedupe",
            "truth_col": "cluster",
            "sources": [{"name": "s1"}, {"name": "s2"}],
            "comparisons": [{"output_column_name": "fn", "comparison_levels": []}],
        })
        con = st.get_duckdb_connection()
        pair_rows = [
            (1, "s1", "10", "s2", "20", 5.0, 0.9, "Alice", "Alice", 0),
            (2, "s1", "02", "s2", "05", 5.0, 0.9, "Bob", "Bob", 0),
            (3, "s1", "02", "s2", "01", 5.0, 0.9, "Carl", "Carl", 0),
            (4, "s1", "01", "s2", "09", 5.0, 0.9, "Dan", "Dan", 0),
            (5, "s1", "a1", "s2", "99", 2.0, 0.8, "A", "Z", 0),
            (6, "s1", "a1", "s2", "05", 2.0, 0.8, "A", "B", 0),
            (7, "s1", "a1", "s2", "02", 2.0, 0.8, "A", "C", 0),
            (8, "s1", "a1", "s2", "11", 2.0, 0.8, "A", "D", 0),
            (9, "s1", "a1", "s2", "01", 2.0, 0.8, "A", "E", 0),
        ]
        # Build >1000 tied edges inside cluster c1 to verify ORDER BY ... LIMIT 1000 determinism.
        c1_nodes = [f"n{i:03d}" for i in range(47)]
        c1_edges = [
            (100 + idx, "s1", c1_nodes[i], "s1", c1_nodes[j], 4.0, 0.95, "X", "X", 0)
            for idx, (i, j) in enumerate((i, j) for i in range(len(c1_nodes)) for j in range(i + 1, len(c1_nodes)))
        ]
        all_edges = pair_rows + c1_edges
        if REVERSE:
            all_edges = list(reversed(all_edges))
        con.execute(
            "CREATE TABLE scored_pairs (id BIGINT, source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE, fn_l VARCHAR, fn_r VARCHAR, gamma_fn INT)"
        )
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", all_edges)

        src1_rows = [("a1", "t1"), ("01", "t2"), ("02", "t3"), ("10", "t1"), *[(n, "tc1") for n in c1_nodes]]
        src2_rows = [("01", "t1"), ("02", "t1"), ("05", "t2"), ("09", "t1"), ("11", "t3"), ("20", "t2"), ("99", "t4")]
        if REVERSE:
            src1_rows = list(reversed(src1_rows))
            src2_rows = list(reversed(src2_rows))
        con.execute("CREATE TABLE src_s1 (unique_id VARCHAR, cluster VARCHAR)")
        con.executemany("INSERT INTO src_s1 VALUES (?, ?)", src1_rows)
        con.execute("CREATE TABLE src_s2 (unique_id VARCHAR, cluster VARCHAR)")
        con.executemany("INSERT INTO src_s2 VALUES (?, ?)", src2_rows)

        c_rows = [("c1", "s1", n) for n in c1_nodes]
        if REVERSE:
            c_rows = list(reversed(c_rows))
        con.execute("CREATE TABLE clusters (cluster_id VARCHAR, source_dataset VARCHAR, unique_id VARCHAR)")
        con.executemany("INSERT INTO clusters VALUES (?, ?, ?)", c_rows)

        pool_dir = pdir / "pairs" / "h0" / "pool"
        pool_dir.mkdir(parents=True, exist_ok=True)
        pool_rows = [
            {"source_dataset_l": "s1", "unique_id_l": "09", "source_dataset_r": "s2", "unique_id_r": "09"},
            {"source_dataset_l": "s1", "unique_id_l": "01", "source_dataset_r": "s2", "unique_id_r": "03"},
            {"source_dataset_l": "s1", "unique_id_l": "01", "source_dataset_r": "s2", "unique_id_r": "02"},
        ]
        if REVERSE:
            pool_rows = list(reversed(pool_rows))
        pq.write_table(pa.Table.from_pylist(pool_rows), pool_dir / "review_pool_v1.parquet")

        with st.get_sqlite_session() as sess:
            sess.add(ModelVersion(
                version="v1", kind="em", settings_json={"link_type": "link_and_dedupe", "unique_id_column_name": "unique_id"},
                blocking_hash="h0", threshold_weight=1.0, applied=True,
            ))
            sess.add(LabelSet(id="ls1", name="main", kind="review"))
            sess.add(LabelSet(id="ls2", name="fallback", kind="review"))
            sess.add(ReviewRound(
                id="rr_oracle", label_set_id="ls1", model_in_version="v1",
                status="in_progress", record_ids_json=["s1:a1"],
            ))

        pred = preview_scored_pairs(limit=3, offset=0, store=st)
        cdet = get_cluster_detail("c1", store=st)
        ticket = issue_tool_ticket(record_id="s1:a1", model_version="v1", scores_visible=True)
        tool_html = get_tool_page(ticket.ticket_id, scores_visible=True, store=st).body.decode("utf-8")
        auto_label_round("rr_oracle", store=st)
        with st.get_sqlite_session() as sess:
            oracle_pairs = sorted(
                (lbl.uid_l, lbl.uid_r)
                for lbl in sess.scalars(select(Label).where(Label.round_id == "rr_oracle")).all()
            )
        with patch("fused_engine.api.routers.review.sample_review_batch_cte", return_value=[]):
            rr_fallback = create_review_round(ReviewRoundCreateRequest(label_set_id="ls2", sample_size=2), store=st)

        print(json.dumps({
            "predict_pairs": [(r.join_key_l, r.join_key_r, r.match_weight) for r in pred.rows],
            "cluster_edges": [(e["unique_id_l"], e["unique_id_r"], e["match_weight"]) for e in cdet.edges],
            "oracle_pairs": oracle_pairs,
            "ticket_has_01": '"unique_id_r": "01"' in tool_html or '"unique_id_r":"01"' in tool_html,
            "ticket_has_99": '"unique_id_r": "99"' in tool_html or '"unique_id_r":"99"' in tool_html,
            "fallback_record_ids": rr_fallback.record_ids,
        }, sort_keys=True))
    finally:
        set_active_store(None)
        st.close()
"""


def test_semantic_suggestion_identical_across_pythonhashseed() -> None:
    """Verify semantic type tie-breaking and matched_rules ordering are invariant across PYTHONHASHSEED."""
    # Arrange & Act
    local = suggest_semantic_type("email_zip", dtype="VARCHAR")
    res_a = _run_with_hashseed("1", _SEMANTIC_PROBE)
    res_b = _run_with_hashseed("99999", _SEMANTIC_PROBE)

    # Assert
    assert res_a == res_b
    assert res_a["r1"]["suggested_type"] == "email"
    assert res_a["r2"]["suggested_type"] == "postal_code"
    assert local.model_dump() == res_a["r1"]


def test_profile_metrics_placeholders_and_breakdown_deterministic_across_hashseed() -> None:
    """Verify placeholder SQL ordering and tied breakdown ORDER BY c DESC, 1 ASC across PYTHONHASHSEED."""
    # Arrange & Act
    res_a = _run_with_hashseed("1", _METRICS_PROBE)
    res_b = _run_with_hashseed("99999", _METRICS_PROBE)

    # Assert
    assert res_a == res_b
    assert res_a["keys"] == [f"ph_{i:02d}" for i in range(10)]
    assert len(res_a["breakdown"]) == 10


def test_unlinkables_chart_derives_per_table_seeds_and_is_hashseed_invariant(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify generate_unlinkables_chart derives distinct per-table seeds and is invariant across PYTHONHASHSEED."""
    # Arrange
    con = ephemeral_duckdb_con
    con.execute("CREATE TABLE t_a (unique_id INT, fn VARCHAR); CREATE TABLE t_b (unique_id INT, fn VARCHAR);")
    con.executemany("INSERT INTO t_a VALUES (?, ?)", [(i, f"N_{i % 5}") for i in range(1, 26)])
    con.executemany("INSERT INTO t_b VALUES (?, ?)", [(i, f"N_{(i + 1) % 5}") for i in range(101, 126)])
    linker = create_splink_linker(
        con,
        {"t_a": "t_a", "t_b": "t_b"},
        {"link_type": "link_only", "comparisons": [cl.ExactMatch("fn")]},
        validate_settings=False,
    )
    calls: list[tuple[int, int]] = []

    def _spy_seed(seed: int, index: int) -> int:
        calls.append((seed, index))
        return derive_table_sample_seed(seed, index)

    monkeypatch.setattr("fused_engine.splink_layer.charts.derive_table_sample_seed", _spy_seed)

    # Act
    chart_local = generate_unlinkables_chart(linker, max_rows=20, seed=77)
    chart_a = _run_with_hashseed("1", _UNLINKABLES_PROBE)
    chart_b = _run_with_hashseed("99999", _UNLINKABLES_PROBE)

    # Assert
    assert isinstance(chart_local, dict)
    assert calls == [(77, 0), (77, 1)]
    assert derive_table_sample_seed(77, 0) != derive_table_sample_seed(77, 1)
    assert chart_a == chart_b


def test_router_tied_weight_tiebreakers_deterministic_across_hashseed() -> None:
    """Verify router ORDER BY ... LIMIT and ROW_NUMBER() tie-breakers across PYTHONHASHSEED and row insertion order."""
    # Arrange & Act
    fwd_1 = _run_with_hashseed("1", _ROUTER_PROBE.replace("__REVERSE_FLAG__", "False"))
    rev_99999 = _run_with_hashseed("99999", _ROUTER_PROBE.replace("__REVERSE_FLAG__", "True"))

    # Assert
    assert fwd_1 == rev_99999
    assert fwd_1["predict_pairs"] == [["01", "09", 5.0], ["02", "01", 5.0], ["02", "05", 5.0]]
    assert len(fwd_1["cluster_edges"]) == 1000
    assert fwd_1["oracle_pairs"] == [["a1", "01"], ["a1", "02"], ["a1", "05"]]
    assert fwd_1["ticket_has_01"] is True
    assert fwd_1["ticket_has_99"] is False
    assert fwd_1["fallback_record_ids"] == ["s1:01:s2:02", "s1:01:s2:03"]


@pytest.mark.asyncio
async def test_project_create_request_seed_round_trip(
    client: AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ProjectCreateRequest(seed=0), seed=1234, and default seed=42 round-trip through project creation."""
    # Arrange
    monkeypatch.setenv("FUSED_DATA_DIR", str(tmp_path / "data"))
    cases = [(None, 42, "p_def"), (0, 0, "p_zero"), (1234, 1234, "p_custom")]

    try:
        # Act & Assert
        for req_seed, expected_seed, folder in cases:
            req = ProjectCreateRequest(name=f"Proj_{folder}", path=str(tmp_path / folder), seed=req_seed)
            payload = req.model_dump(exclude_none=True)
            resp = await client.post("/api/v1/projects/create", json=payload)
            assert resp.status_code == 200
            cfg_resp = await client.get("/api/v1/projects/config")
            assert cfg_resp.status_code == 200
            assert cfg_resp.json()["seed"] == expected_seed
            assert (await client.post("/api/v1/projects/close")).status_code == 200

        bad_resp = await client.post(
            "/api/v1/projects/create", json={"name": "BadSeed", "path": str(tmp_path / "p_bad"), "seed": -1}
        )
        assert bad_resp.status_code == 422
    finally:
        set_active_store(None)


def test_profile_sampling_and_semantic_cur_deterministic_across_seeds(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify compute_top_frequencies, compute_histogram_buckets, and suggest_semantic_type cur sampling are seed-deterministic."""
    from fused_engine.profile import compute_histogram_buckets, compute_top_frequencies

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE VIEW src_sem_seed AS SELECT i AS id, 'user' || (i % 50) || '@example.com' AS col_x FROM range(500) t(i)"
    )
    s1 = suggest_semantic_type("col_x", "VARCHAR", cur=con, source_name="sem_seed", seed=17)
    s2 = suggest_semantic_type("col_x", "VARCHAR", cur=con, source_name="sem_seed", seed=17)
    assert s1 == s2
    assert s1.suggested_type == "email"

    con.execute("CREATE TABLE t_seed_big AS SELECT i % 25 AS grp, (i % 100)::DOUBLE AS val FROM range(100050) t(i)")
    f1 = compute_top_frequencies(con, "t_seed_big", "grp", limit=5, total_rows=100_050, seed=77)
    f2 = compute_top_frequencies(con, "t_seed_big", "grp", limit=5, total_rows=100_050, seed=77)
    assert f1 == f2

    h1 = compute_histogram_buckets(con, "t_seed_big", "val", dtype="DOUBLE", num_bins=5, total_rows=100_050, seed=77)
    h2 = compute_histogram_buckets(con, "t_seed_big", "val", dtype="DOUBLE", num_bins=5, total_rows=100_050, seed=77)
    assert h1 == h2
