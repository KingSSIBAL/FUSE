"""Unit tests for 2-source SBL DuckDB component partitioning, source sanitization, and single-pass graph metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from fused_engine.splink_layer import cluster

if TYPE_CHECKING:
    import duckdb


def test_pa1_a5_01_and_pa1_a5_02_bipartite_sbl_partitioning_and_skip_sorted_edges(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PA1-A5-01/02: 2-source SBL resolves isolated 1-to-1 edges in DuckDB, solves multi-hop components per component, flushes in chunks, and skips _fused_sbl_edges."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE bp_nodes (unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO bp_nodes VALUES "
        "('1', 's_a'), ('1', 's_b'), "
        "('2', 's_a'), ('2', 's_b'), "
        "('10', 's_a'), ('11', 's_a'), ('10', 's_b'), ('11', 's_b'), "
        "('20', 's_a'), ('21', 's_a'), ('22', 's_a'), ('20', 's_b'), ('21', 's_b'), ('22', 's_b'), "
        "('99', 's_a'); "
        "CREATE TABLE bp_edges (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO bp_edges VALUES "
        # Two isolated 1-to-1 edges resolved purely in DuckDB (_fused_sbl_iso)
        "('1', 's_a', '1', 's_b', 6.0), "
        "('2', 's_a', '2', 's_b', 5.0), "
        # 4-node augmenting path: greedy picks (10,10)=9.0 leaving 11 unmatched; exact picks (10,11)=8 + (11,10)=8 = 16
        "('10', 's_a', '10', 's_b', 9.0), "
        "('10', 's_a', '11', 's_b', 8.0), "
        "('11', 's_a', '10', 's_b', 8.0), "
        # 6-node multi-hop chain requiring multiple SQL pointer-jumping iterations
        "('20', 's_a', '20', 's_b', 4.0), "
        "('20', 's_a', '21', 's_b', 7.0), "
        "('21', 's_a', '21', 's_b', 4.0), "
        "('21', 's_a', '22', 's_b', 7.0), "
        "('22', 's_a', '22', 's_b', 4.0);"
    )

    executed_sqls: list[str] = []

    class _ConSpy:
        def __init__(self, raw: duckdb.DuckDBPyConnection) -> None:
            self._raw = raw

        def execute(self, sql: str, params: Any = None) -> Any:
            executed_sqls.append(sql)
            return self._raw.execute(sql, params) if params is not None else self._raw.execute(sql)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._raw, name)

    monkeypatch.setattr(cluster, "_SBL_BMAP_FLUSH_SIZE", 1)
    monkeypatch.setattr(cluster, "_GM_FETCH_CHUNK_SIZE", 2)
    spy_con: Any = _ConSpy(con)

    cluster.cluster_single_best_links_standalone(
        spy_con, "bp_nodes", "bp_edges", "bp_out", ties_method="lowest_id", threshold_match_weight=0.0
    )
    cmap = {
        (str(s), str(u)): str(c)
        for c, u, s in con.execute("SELECT cluster_id, unique_id, source_dataset FROM bp_out").fetchall()
    }

    # PA1-A5-02: _fused_sbl_edges is never materialized on the 2-source bipartite path
    assert not any("CREATE OR REPLACE TEMP TABLE _fused_sbl_edges" in q for q in executed_sqls)
    # Isolated 1-to-1 pairs matched
    assert cmap[("s_a", "1")] == cmap[("s_b", "1")]
    assert cmap[("s_a", "2")] == cmap[("s_b", "2")]
    # Augmenting path optimal matching: (s_a:10 <-> s_b:11) and (s_a:11 <-> s_b:10)
    assert cmap[("s_a", "10")] == cmap[("s_b", "11")]
    assert cmap[("s_a", "11")] == cmap[("s_b", "10")]
    # 6-node chain optimal matching: (s_a:20 <-> s_b:21), (s_a:21 <-> s_b:22), (s_a:22 <-> s_b:22? no, 20-20=4, 21-21=4, 22-22=4 = 12 vs 20-21=7 + 21-22=7 = 14!)
    assert cmap[("s_a", "20")] == cmap[("s_b", "21")]
    assert cmap[("s_a", "21")] == cmap[("s_b", "22")]
    # Unmatched singleton preserved
    assert cmap[("s_a", "99")] == "s_a:99"


def test_pa1_a5_08_sbl_null_empty_and_special_char_sources_do_not_collide(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify PA1-A5-08: NULL and empty source_dataset rows stay distinct singletons rather than colliding with 's_0'."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE sp_nodes (unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO sp_nodes VALUES "
        "('1', 'crm-east'), ('2', 'erp.west'), ('3', 'pos/south'), ('4', NULL), ('5', ''); "
        "CREATE TABLE sp_edges (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO sp_edges VALUES "
        "('1', 'crm-east', '2', 'erp.west', 8.0), "
        "('1', 'crm-east', '4', NULL, 9.5), "
        "('2', 'erp.west', '5', '', 9.5);"
    )

    cluster.cluster_single_best_links_standalone(con, "sp_nodes", "sp_edges", "sp_out", ties_method="lowest_id")
    rows = {str(u): str(c) for c, u in con.execute("SELECT cluster_id, unique_id FROM sp_out").fetchall()}
    # Valid cross-source pair ('1' in crm-east, '2' in erp.west) links cleanly; NULL ('4') and empty ('5') never alias to s_0
    assert rows["1"] == rows["2"]
    assert rows["4"] != rows["1"]
    assert rows["5"] != rows["2"]
    assert len({rows["1"], rows["3"], rows["4"], rows["5"]}) == 4


def test_pa1_a5_03_single_pass_graph_metrics_cliques_hairballs_and_batches(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PA1-A5-03: compute_splink_graph_metrics computes single-pass stats and __gm_cid-filtered batches accurately."""
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE gm3_cl (cluster_id VARCHAR, unique_id VARCHAR); "
        "INSERT INTO gm3_cl VALUES "
        "('sng', 'u0'), "
        "('clq', 'q1'), ('clq', 'q2'), ('clq', 'q3'), "
        "('ch1', 'a1'), ('ch1', 'a2'), ('ch1', 'a3'), "
        "('ch2', 'b1'), ('b2', 'b2'), "
        "('hb', 'h1'), ('hb', 'h2'), ('hb', 'h3'), ('hb', 'h4'), ('hb', 'h5'); "
        "UPDATE gm3_cl SET cluster_id = 'ch2' WHERE unique_id = 'b2'; "
        "CREATE TABLE gm3_ed (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO gm3_ed VALUES "
        "('q1', 'q2', 5.0), ('q2', 'q3', 5.0), ('q1', 'q3', 5.0), "
        "('a1', 'a2', 5.0), ('a2', 'a3', 5.0), "
        "('b1', 'b2', 5.0), "
        "('h1', 'h2', 5.0), ('h2', 'h3', 5.0), ('h3', 'h4', 5.0), ('h4', 'h5', 5.0);"
    )

    monkeypatch.setattr(cluster, "GM_BATCH_EDGE_LIMIT", 1)
    cent, bridges, dens = cluster.compute_splink_graph_metrics(con, "gm3_cl", "gm3_ed", hairball_node_cutoff=4)
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_fused_gm_%' OR table_name LIKE '__splink__%'"
        ).fetchall()
    ]

    assert dens["clq"] == pytest.approx(1.0)
    assert dens["ch1"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert dens["ch2"] == pytest.approx(1.0)
    assert dens["hb"] == pytest.approx(0.4, abs=1e-4)
    assert cent["q1"] == pytest.approx(1.0)
    assert ("a1", "a2") in bridges
    assert ("a2", "a3") in bridges
    assert ("b1", "b2") in bridges
    assert leaked == []
