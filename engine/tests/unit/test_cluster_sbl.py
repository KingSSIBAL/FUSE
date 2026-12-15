"""Unit tests for 2-source SBL DuckDB component partitioning, source sanitization, and single-pass graph metrics."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

import pytest

from fused_engine.splink_layer import cluster
from tests.conftest import capped_examples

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

    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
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
    # Unmatched singleton preserved (PR43-01 injective S<len>:<src>:<uid> key)
    assert cmap[("s_a", "99")] == "S3:s_a:99"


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

    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "sp_nodes", "sp_edges", "sp_out", ties_method="lowest_id"
    )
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
    cent, bridges, dens = importlib.import_module("fused_engine.splink_layer.cluster").compute_splink_graph_metrics(
        con, "gm3_cl", "gm3_ed", hairball_node_cutoff=4
    )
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


def _bruteforce_max_matching_obj(edges: list[tuple[str, str, float]], tau: float, max_k: int) -> float:
    import itertools

    valid = [(u, v, (w - tau) + 1e-6) for u, v, w in edges if w >= tau]
    best = 0.0
    for k in range(1, max_k + 1):
        for comb in itertools.combinations(valid, k):
            if len({u for u, _, _ in comb}) == k and len({v for _, v, _ in comb}) == k:
                best = max(best, sum(ew for _, _, ew in comb))
    return best


def test_prop_sbl_two_source_mixed_threshold_matches_bruteforce_oracle() -> None:
    """Property (Hypothesis): 2-source exact SBL filters w < tau and maximizes sum(w - tau + 1e-6) over {e: w >= tau} ONLY."""
    import duckdb
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @st.composite
    def _bipartite_instance(draw: st.DrawFn) -> tuple[list[tuple[str, str, float]], float]:
        nl = draw(st.integers(min_value=1, max_value=4))
        nr = draw(st.integers(min_value=1, max_value=4))
        all_pairs = [(f"l{i}", f"r{j}") for i in range(nl) for j in range(nr)]
        chosen = draw(st.lists(st.sampled_from(all_pairs), min_size=1, max_size=len(all_pairs), unique=True))
        edges = [
            (u, v, draw(st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False)))
            for u, v in chosen
        ]
        tau = draw(st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False))
        return edges, tau

    con = duckdb.connect(":memory:")
    try:

        @given(inst=_bipartite_instance())
        @settings(max_examples=capped_examples(35), deadline=None)
        def _check(inst: tuple[list[tuple[str, str, float]], float]) -> None:
            edges, tau = inst
            l_nodes = sorted({u for u, _, _ in edges})
            r_nodes = sorted({v for _, v, _ in edges})
            con.execute("CREATE OR REPLACE TABLE sbl_n (unique_id VARCHAR, source_dataset VARCHAR)")
            con.executemany(
                "INSERT INTO sbl_n VALUES (?, ?)", [(u, "a") for u in l_nodes] + [(v, "b") for v in r_nodes]
            )
            con.execute(
                "CREATE OR REPLACE TABLE sbl_e (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE)"
            )
            con.executemany("INSERT INTO sbl_e VALUES (?, 'a', ?, 'b', ?)", edges)
            importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
                con, "sbl_n", "sbl_e", "sbl_out", ties_method="lowest_id", threshold_match_weight=tau
            )
            by_cid: dict[str, list[tuple[str, str]]] = {}
            for cid, src, uid in con.execute("SELECT cluster_id, source_dataset, unique_id FROM sbl_out").fetchall():
                by_cid.setdefault(str(cid), []).append((str(src), str(uid)))
            edge_w = {(u, v): w for u, v, w in edges}
            matched_pairs: list[tuple[str, str]] = []
            for members in by_cid.values():
                assert len(members) <= 2
                if len(members) == 2:
                    by_s = dict(members)
                    assert set(by_s) == {"a", "b"}
                    pair = (by_s["a"], by_s["b"])
                    assert edge_w[pair] >= tau
                    matched_pairs.append(pair)
            actual_obj = sum((edge_w[p] - tau) + 1e-6 for p in matched_pairs)
            best_obj = _bruteforce_max_matching_obj(edges, tau, min(len(l_nodes), len(r_nodes)))
            assert actual_obj == pytest.approx(best_obj, abs=1e-6)

        _check()
    finally:
        con.close()


def test_sbl_constants_prob_thresholds_and_streaming_batches(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SBL default constants, match_probability threshold conversion boundaries, unweighted thresholds, and multi-batch component streaming."""
    from fused_engine.splink_layer.cluster import sbl_prep

    assert (cluster._GM_FETCH_CHUNK_SIZE, cluster._SBL_BIPARTITE_MAX_COMP_EDGES, cluster._SBL_BMAP_FLUSH_SIZE) == (
        10_000,
        50_000,
        25_000,
    )
    assert sbl_prep._sanitize_sbl_sources(["a", "b"], "") == (["a", "b"], "")

    con = ephemeral_duckdb_con
    # 1. 2-source match_probability-only thresholds + both match_weight & match_probability precedence
    con.execute(
        "CREATE TABLE mp_n (unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO mp_n VALUES ('1','a'),('2','a'),('3','a'),('4','a'),('5','a'),"
        "('1','b'),('2','b'),('3','b'),('4','b'),('5','b'); "
        "CREATE TABLE mp_e (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_probability DOUBLE); "
        "INSERT INTO mp_e VALUES "
        "('1','a','1','b',0.1),('2','a','2','b',0.4),('3','a','3','b',0.6),('4','a','4','b',0.8),('5','a','5','b',1.0); "
        "CREATE TABLE mp_mw_e (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO mp_mw_e VALUES ('1','a','1','b',0.8,0.8),('2','a','2','b',1.5,0.8);"
    )
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "mp_n", "mp_mw_e", "mp_mw_o", threshold_match_weight=1.0
    )
    assert (
        sum(1 for _, c in con.execute("SELECT cluster_id, COUNT(*) FROM mp_mw_o GROUP BY 1").fetchall() if c == 2) == 1
    )
    for tw, exp_pairs in ((None, 5), (-1500.0, 5), (-1.0, 4), (0.0, 3), (1.0, 2), (1500.0, 1)):
        importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
            con, "mp_n", "mp_e", "mp_out", threshold_match_weight=tw
        )
        n_pairs = sum(
            1 for (_, cnt) in con.execute("SELECT cluster_id, COUNT(*) FROM mp_out GROUP BY 1").fetchall() if cnt == 2
        )
        assert n_pairs == exp_pairs

    # Unweighted single-source threshold: -1.0 keeps, 0.0 keeps, 0.5 drops
    con.execute(
        "CREATE TABLE uw_n (unique_id INT); INSERT INTO uw_n VALUES (1),(2); "
        "CREATE TABLE uw_e (unique_id_l INT, unique_id_r INT); INSERT INTO uw_e VALUES (1,2);"
    )
    for tw, exp_clusters in ((-1.0, 1), (0.0, 1), (0.5, 2)):
        importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
            con, "uw_n", "uw_e", "uw_out", threshold_match_weight=tw
        )
        assert len({r[0] for r in con.execute("SELECT cluster_id FROM uw_out").fetchall()}) == exp_clusters


def test_sbl_streaming_batches_and_single_source_int_flush(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify multi-batch component streaming (chunk_sz=12 -> step=3), flush_sz=4, and single-source int ID flushes."""
    from fused_engine.splink_layer.cluster import sbl as sbl_mod

    con = ephemeral_duckdb_con
    # 5 nontrivial 2x2 components streamed in 2 batches (chunk_sz=12 -> step=3: [1..3],[4..6]) and flushed at flush_sz=4
    con.execute("CREATE TABLE st5_n (unique_id VARCHAR, source_dataset VARCHAR)")
    con.execute(
        "CREATE TABLE st5_e (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE)"
    )
    for c in range(5):
        u0, u1 = f"c{c}_0", f"c{c}_1"
        con.executemany("INSERT INTO st5_n VALUES (?, ?)", [(u0, "aa"), (u1, "aa"), (u0, "b"), (u1, "b")])
        con.executemany(
            "INSERT INTO st5_e VALUES (?, 'aa', ?, 'b', ?)",
            [(u0, u0, 9.0), (u0, u1, 5.0), (u1, u0, 5.0), (u1, u1, 9.0)],
        )
    flush_lens: list[int] = []
    between_sqls: list[str] = []
    orig_flush = sbl_mod._flush_bipartite_pairs

    def _spy_flush(c: Any, r: Any, buf: list[tuple[str, str]], **kw: Any) -> None:
        if buf:
            flush_lens.append(len(buf))
        orig_flush(c, r, buf, **kw)

    class _StreamSpy:
        def __init__(self, raw: duckdb.DuckDBPyConnection) -> None:
            self._raw = raw

        def execute(self, sql: str, params: Any = None) -> Any:
            if "WHERE comp_rn BETWEEN" in sql:
                between_sqls.append(sql)
            return self._raw.execute(sql, params) if params is not None else self._raw.execute(sql)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._raw, name)

    monkeypatch.setattr(cluster, "_GM_FETCH_CHUNK_SIZE", 16)
    monkeypatch.setattr(cluster, "_SBL_BMAP_FLUSH_SIZE", 4)
    monkeypatch.setattr(sbl_mod, "_flush_bipartite_pairs", _spy_flush)
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        _StreamSpy(con), "st5_n", "st5_e", "st5_out", threshold_match_weight=0.0
    )
    out_rows = con.execute("SELECT cluster_id, unique_id, source_dataset FROM st5_out").fetchall()
    assert len(out_rows) == 20
    assert len(between_sqls) == 2
    assert "BETWEEN 1 AND 4" in between_sqls[0]
    assert "BETWEEN 5 AND 8" in between_sqls[1]
    assert flush_lens == [8, 2]
    assert all(str(r[0]).startswith("S1:b:") for r in out_rows)
    assert len({r[0] for r in out_rows}) == 10

    # step=1 streaming (chunk_sz=4) with flush_sz=4 on 3 components (2 pairs each) -> flushes [4, 2], NOT [2, 2, 2]
    con.execute("CREATE TABLE st3_n AS SELECT * FROM st5_n WHERE unique_id < 'c3_0'")
    con.execute("CREATE TABLE st3_e AS SELECT * FROM st5_e WHERE unique_id_l < 'c3_0'")
    flush_lens.clear()
    between_sqls.clear()
    monkeypatch.setattr(cluster, "_GM_FETCH_CHUNK_SIZE", 4)
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        _StreamSpy(con), "st3_n", "st3_e", "st3_out", threshold_match_weight=0.0
    )
    assert len(between_sqls) == 3
    assert "BETWEEN 1 AND 1" in between_sqls[0]
    assert flush_lens == [4, 2]

    # Single-source integer IDs (9, 10) + multi-chunk flush (flush_sz=1)
    con.execute(
        "CREATE TABLE ss_i_n (unique_id INT); INSERT INTO ss_i_n VALUES (8),(9),(10),(11),(12),(13); "
        "CREATE TABLE ss_i_e (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
        "INSERT INTO ss_i_e VALUES (8,9,10.0),(9,10,9.0),(10,11,8.0),(11,12,7.0),(12,13,6.0);"
    )
    flush_lens.clear()
    monkeypatch.setattr(cluster, "_SBL_BMAP_FLUSH_SIZE", 1)
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "ss_i_n", "ss_i_e", "ss_i_o"
    )
    ss_map = dict(con.execute("SELECT unique_id, cluster_id FROM ss_i_o").fetchall())
    assert ss_map[8] == ss_map[9] == "8"
    assert ss_map[10] == ss_map[11] == "10"
    assert flush_lens == [1, 1, 1]


def test_sbl_greedy_fallback_drop_ties_long_chain_and_gm_batches(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SBL greedy fallback, drop-ties weight scaling, 10-node chain propagation, and 3-source empty cross-edges."""
    con = ephemeral_duckdb_con
    # 1. Greedy fallback on 4-edge component with _SBL_BIPARTITE_MAX_COMP_EDGES=3 vs exact on 3-edge component
    con.execute(
        "CREATE TABLE gr_n (unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO gr_n VALUES ('1','a'),('2','a'),('1','b'),('2','b'); "
        "CREATE TABLE gr_e4 (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO gr_e4 VALUES ('1','a','1','b',9.0),('1','a','2','b',8.0),('2','a','1','b',8.0),('2','a','2','b',1.0); "
        "CREATE TABLE gr_e3 AS SELECT * FROM gr_e4 WHERE match_weight >= 8.0;"
    )
    monkeypatch.setattr(cluster, "_SBL_BIPARTITE_MAX_COMP_EDGES", 3)
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "gr_n", "gr_e4", "gr_o4", threshold_match_weight=0.0
    )
    m4 = {(s, u): c for c, u, s in con.execute("SELECT cluster_id, unique_id, source_dataset FROM gr_o4").fetchall()}
    assert m4[("a", "1")] == m4[("b", "1")]
    assert m4[("a", "2")] == m4[("b", "2")]
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "gr_n", "gr_e3", "gr_o3", threshold_match_weight=0.0
    )
    m3 = {(s, u): c for c, u, s in con.execute("SELECT cluster_id, unique_id, source_dataset FROM gr_o3").fetchall()}
    assert m3[("a", "1")] == m3[("b", "2")]
    assert m3[("a", "2")] == m3[("b", "1")]
    monkeypatch.undo()

    # 2. Drop-ties tolerance scaling (small 0.5 vs 0.5-1.5e-9 kept; large 10.0 vs 10.0-5e-9 dropped) + default seed=42
    con.execute(
        "CREATE TABLE dt_n (unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO dt_n VALUES ('1','a'),('1','b'),('2','b'); "
        "CREATE TABLE dt_sm (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO dt_sm VALUES ('1','a','1','b',0.5),('1','a','2','b',0.4999999985); "
        "CREATE TABLE dt_lg (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO dt_lg VALUES ('1','a','1','b',10.0),('1','a','2','b',9.999999995);"
    )
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "dt_n", "dt_sm", "dt_sm_o", ties_method="drop", threshold_match_weight=0.0
    )
    assert len({r[0] for r in con.execute("SELECT cluster_id FROM dt_sm_o").fetchall()}) == 2
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "dt_n", "dt_lg", "dt_lg_o", ties_method="drop", threshold_match_weight=0.0
    )
    assert len({r[0] for r in con.execute("SELECT cluster_id FROM dt_lg_o").fetchall()}) == 3

    # Greedy fallback with equal weights checks (e[3], e[0], e[1]) tie-breaking across random seeds
    con.execute(
        "CREATE TABLE greq_e (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO greq_e VALUES ('1','a','1','b',5.0),('1','a','2','b',5.0),('2','a','1','b',5.0),('2','a','2','b',5.0);"
    )
    monkeypatch.setattr(cluster, "_SBL_BIPARTITE_MAX_COMP_EDGES", 3)
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "gr_n", "greq_e", "greq_low", ties_method="lowest_id"
    )
    m_low = {
        (s, u): c for c, u, s in con.execute("SELECT cluster_id, unique_id, source_dataset FROM greq_low").fetchall()
    }
    assert m_low[("a", "1")] == m_low[("b", "1")]
    rand_pairs: set[bool] = set()
    for sd in range(1, 12):
        importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
            con, "gr_n", "greq_e", f"greq_r{sd}", ties_method="random", seed=sd
        )
        mr = {
            (s, u): c
            for c, u, s in con.execute(f"SELECT cluster_id, unique_id, source_dataset FROM greq_r{sd}").fetchall()
        }
        rand_pairs.add(mr[("a", "1")] == mr[("b", "1")])
    assert rand_pairs == {True, False}
    monkeypatch.undo()

    # Alternating heavy 10-node chain requiring multi-iter pointer jumping (single iter splits components & duplicates nodes)
    con.execute("CREATE TABLE ch10_n (unique_id VARCHAR, source_dataset VARCHAR)")
    con.execute(
        "CREATE TABLE ch10_e (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE)"
    )
    for i in range(5):
        con.executemany("INSERT INTO ch10_n VALUES (?, ?)", [(f"u{i}", "a"), (f"v{i}", "b")])
        con.execute("INSERT INTO ch10_e VALUES (?, 'a', ?, 'b', 2.0)", [f"u{i}", f"v{i}"])
        if i + 1 < 5:
            con.execute("INSERT INTO ch10_e VALUES (?, 'a', ?, 'b', 9.0)", [f"u{i}", f"v{i + 1}"])
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "ch10_n", "ch10_e", "ch10_o", threshold_match_weight=0.0
    )
    ch10_rows = con.execute("SELECT cluster_id, unique_id, source_dataset FROM ch10_o").fetchall()
    assert len(ch10_rows) == 10
    assert len({r[0] for r in ch10_rows}) == 6

    # Edge table with only source_dataset_r (no source_dataset on nodes) must keep hs=False
    con.execute(
        "CREATE TABLE hs_n (unique_id INT); INSERT INTO hs_n VALUES (1),(2); "
        "CREATE TABLE hs_e (unique_id_l INT, unique_id_r INT, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO hs_e VALUES (1,2,'b',5.0);"
    )
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "hs_n", "hs_e", "hs_o"
    )
    assert len({r[0] for r in con.execute("SELECT cluster_id FROM hs_o").fetchall()}) == 1

    con.execute(
        "CREATE TABLE s3_intra_n (unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO s3_intra_n VALUES ('1','a'),('2','a'),('1','b'),('1','c'); "
        "CREATE TABLE s3_intra_e (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO s3_intra_e VALUES ('1','a','2','a',9.0);"
    )
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "s3_intra_n", "s3_intra_e", "s3_intra_o"
    )
    assert len({r[0] for r in con.execute("SELECT cluster_id FROM s3_intra_o").fetchall()}) == 4


def test_gm_singletons_empty_batch_packing_and_5k_boundary(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify graph metrics singletons/empty tables, batch packing (limit=3 and limit=1), and exact 5000-edge hairball boundary."""
    from fused_engine.splink_layer.cluster import graph_metrics as gm_mod

    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE gm_sng (cluster_id VARCHAR, unique_id INT); INSERT INTO gm_sng VALUES ('s1',1),('s2',2); "
        "CREATE TABLE gm_emp (cluster_id VARCHAR, unique_id INT); "
        "CREATE TABLE gm_e0 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
        "CREATE TABLE gm_p3 (cluster_id VARCHAR, unique_id INT); "
        "INSERT INTO gm_p3 VALUES ('a',1),('a',2),('a',3),('b',4),('b',5),('b',6),('c',7),('c',8),('c',9); "
        "CREATE TABLE gm_ep3 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); "
        "INSERT INTO gm_ep3 VALUES (1,2,5.0),(2,3,5.0),(4,5,5.0),(5,6,5.0),(7,8,5.0),(8,9,5.0); "
        "CREATE TABLE gm_p2 (cluster_id VARCHAR, unique_id INT); INSERT INTO gm_p2 VALUES ('x',1),('x',2),('y',3),('y',4); "
        "CREATE TABLE gm_ep2 (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO gm_ep2 VALUES (1,2,5.0),(3,4,5.0);"
    )
    assert importlib.import_module("fused_engine.splink_layer.cluster").compute_splink_graph_metrics(
        con, "gm_sng", "gm_e0"
    ) == ({}, [], {})
    assert importlib.import_module("fused_engine.splink_layer.cluster").compute_splink_graph_metrics(
        con, "gm_emp", "gm_e0"
    ) == ({}, [], {})
    gm_calls = 0
    orig_gm = gm_mod._run_splink_gm

    def _spy_gm(*a: Any, **kw: Any) -> None:
        nonlocal gm_calls
        gm_calls += 1
        orig_gm(*a, **kw)

    monkeypatch.setattr(gm_mod, "_run_splink_gm", _spy_gm)
    monkeypatch.setattr(cluster, "GM_BATCH_EDGE_LIMIT", 3)
    _, br_p3, _ = importlib.import_module("fused_engine.splink_layer.cluster").compute_splink_graph_metrics(
        con, "gm_p3", "gm_ep3"
    )
    assert gm_calls == 3
    assert len(br_p3) == 6
    gm_calls = 0
    monkeypatch.setattr(cluster, "GM_BATCH_EDGE_LIMIT", 1)
    _, br_p2, _ = importlib.import_module("fused_engine.splink_layer.cluster").compute_splink_graph_metrics(
        con, "gm_p2", "gm_ep2"
    )
    assert gm_calls == 2
    assert len(br_p2) == 2
    monkeypatch.undo()
    # Exact 5000-edge boundary (not hairball) vs 5001 edges (hairball) at cutoff=200 (max(5000, 2000) == 5000)
    con.execute(
        "CREATE TABLE gm_5k_c AS SELECT 'c5k' AS cluster_id, i::INT AS unique_id FROM range(1, 102) t(i); "
        "CREATE TABLE gm_5k_e AS SELECT a.i::INT AS unique_id_l, b.i::INT AS unique_id_r, 5.0::DOUBLE AS match_weight "
        "FROM range(1, 102) a(i) JOIN range(1, 102) b(i) ON a.i < b.i LIMIT 5000;"
    )
    c5k, _, d5k = importlib.import_module("fused_engine.splink_layer.cluster").compute_splink_graph_metrics(
        con, "gm_5k_c", "gm_5k_e", hairball_node_cutoff=200
    )
    assert len(c5k) == 101
    assert d5k["c5k"] > 0.9
    con.execute("INSERT INTO gm_5k_e VALUES (1, 101, 5.0)")
    c5k1, _, d5k1 = importlib.import_module("fused_engine.splink_layer.cluster").compute_splink_graph_metrics(
        con, "gm_5k_c", "gm_5k_e", hairball_node_cutoff=200
    )
    assert c5k1 == {}
    assert "c5k" in d5k1
    # Edge table with only node_id_l (unique_id_r + match_probability present) exercises need_uid_l alone
    con.execute(
        "CREATE TABLE gm_nl_c (cluster_id VARCHAR, unique_id INT); INSERT INTO gm_nl_c VALUES ('c1',1),('c1',2); "
        "CREATE TABLE gm_nl_e (node_id_l INT, unique_id_r INT, match_probability DOUBLE); INSERT INTO gm_nl_e VALUES (1,2,0.9);"
    )
    _, br_nl, _ = importlib.import_module("fused_engine.splink_layer.cluster").compute_splink_graph_metrics(
        con, "gm_nl_c", "gm_nl_e"
    )
    assert br_nl == [(1, 2)]


def test_sbl_random_and_highest_weight(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE sbl_n2 (unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO sbl_n2 VALUES ('1', 's_a'), ('2', 's_b'), ('3', 's_b'); "
        "CREATE TABLE sbl_e2 (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO sbl_e2 VALUES ('1', 's_a', '2', 's_b', 0.5), ('1', 's_a', '3', 's_b', 0.5); "
    )
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "sbl_n2", "sbl_e2", "sbl_out1", ties_method="random"
    )
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "sbl_n2", "sbl_e2", "sbl_out2", ties_method="highest_weight"
    )
    importlib.import_module("fused_engine.splink_layer.cluster").cluster_single_best_links_standalone(
        con, "sbl_n2", "sbl_e2", "sbl_out3", threshold_match_weight=0.0
    )


def test_graph_metrics_zero_copy_and_hairball(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE gm_hb_c (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO gm_hb_c VALUES ('hb1', '0', 'a');"
    )
    for i in range(1, 10):
        con.execute(f"INSERT INTO gm_hb_c VALUES ('hb1', '{i}', 'a');")

    con.execute(
        "CREATE TABLE gm_hb_e (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, source_dataset_l VARCHAR, source_dataset_r VARCHAR); "
    )
    for i in range(10):
        for j in range(i + 1, 10):
            con.execute(f"INSERT INTO gm_hb_e VALUES ('{i}', '{j}', 1.0, 'a', 'a');")

    _cent, _bridges, dens = importlib.import_module("fused_engine.splink_layer.cluster").compute_splink_graph_metrics(
        con, "gm_hb_c", "gm_hb_e", hairball_node_cutoff=4, include_cluster_density=True
    )
    assert "hb1" in dens

    con.execute(
        "CREATE TABLE gm_zc_c (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
        "INSERT INTO gm_zc_c VALUES ('c1', 'n1', 'a'), ('c1', 'n2', 'a'); "
        "CREATE TABLE gm_zc_e (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, source_dataset_l VARCHAR, source_dataset_r VARCHAR); "
        "INSERT INTO gm_zc_e VALUES ('n1', 'n2', 1.0, 'a', 'a');"
    )
    _cent2, _bridges2, _dens2 = importlib.import_module(
        "fused_engine.splink_layer.cluster"
    ).compute_splink_graph_metrics(con, "gm_zc_c", "gm_zc_e", include_cluster_density=True)
