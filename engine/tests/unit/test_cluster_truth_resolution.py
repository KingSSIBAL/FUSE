"""Unit tests for decomposed multi-source ground-truth column resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import duckdb

from fused_engine.cluster.metrics import resolve_all_truth_tables, resolve_truth_table_and_col
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from pathlib import Path


def test_resolve_all_truth_tables_per_source_override_and_opt_out(tmp_path: Path) -> None:
    """Per-source truth_col overrides root truth_col, and '__none__' opts a source out."""
    with ProjectStore(tmp_path / "truth_res") as store:
        store.initialize_layout("TruthRes")
        cfg: dict[str, Any] = {
            "link_mode": "link_and_dedupe",
            "truth_col": "root_gt",
            "sources": [
                {"name": "alpha", "table": "src_alpha", "truth_col": "alpha_gt"},
                {"name": "beta", "table": "src_beta", "truth_col": "__none__"},
                {"name": "gamma", "table": "src_gamma"},
                {"name": "delta", "table": "src_delta"},
            ],
        }
        store.write_config(cfg)
        con = duckdb.connect(":memory:")
        try:
            con.execute("CREATE TABLE src_alpha (unique_id BIGINT, alpha_gt VARCHAR, root_gt VARCHAR)")
            con.execute("CREATE TABLE src_beta (unique_id BIGINT, root_gt VARCHAR, cluster VARCHAR)")
            con.execute("CREATE TABLE src_gamma (unique_id BIGINT, root_gt VARCHAR)")
            con.execute("CREATE TABLE src_delta (unique_id BIGINT, cluster VARCHAR)")
            resolved = resolve_all_truth_tables(con, store, cfg=cfg)
            by_tbl = {tbl: (uid, col) for tbl, uid, col in resolved}
            assert by_tbl == {
                "src_alpha": ("unique_id", "alpha_gt"),
                "src_gamma": ("unique_id", "root_gt"),
                "src_delta": ("unique_id", "cluster"),
            }
            assert "src_beta" not in by_tbl

            # Explicit root "__none__" disables sources without an explicit per-source override
            disabled_cfg = {**cfg, "truth_col": "__none__"}
            resolved_disabled = resolve_all_truth_tables(con, store, cfg=disabled_cfg)
            assert [(tbl, col) for tbl, _, col in resolved_disabled] == [("src_alpha", "alpha_gt")]
        finally:
            con.close()


def test_resolve_truth_table_and_col_explicit_truth_col_and_fallback(tmp_path: Path) -> None:
    """Explicit truth_col parameter selects matching column and returns None when missing."""
    with ProjectStore(tmp_path / "truth_single") as store:
        store.initialize_layout("TruthSingle")
        cfg: dict[str, Any] = {"link_mode": "dedupe_only", "sources": [{"name": "people", "table": "src_people"}]}
        store.write_config(cfg)
        con = duckdb.connect(":memory:")
        try:
            con.execute("CREATE TABLE src_people (record_id VARCHAR, custom_entity VARCHAR)")
            hit = resolve_truth_table_and_col(con, store, truth_col="CUSTOM_ENTITY", cfg=cfg)
            assert hit == ("src_people", "record_id", "custom_entity")

            miss = resolve_truth_table_and_col(con, store, truth_col="__none__", cfg=cfg)
            assert miss is None
        finally:
            con.close()


def test_truth_resolution_constants_summary_and_strip_pfx() -> None:
    """Verify truth_resolution constants, GraphMetricsSummary defaults, and _strip_pfx_uid_sql kwonly default."""
    from fused_engine.cluster.metrics import truth_resolution

    assert (
        truth_resolution.TRUTH_PAIR_CAP,
        truth_resolution.HAIRBALL_NODE_LIMIT,
        truth_resolution.HAIRBALL_EDGE_LIMIT,
    ) == (50_000_000, 500, 5000)

    gm = truth_resolution.GraphMetricsSummary()
    assert (
        gm.total_clusters,
        gm.singletons,
        gm.multi_record_clusters,
        gm.max_cluster_size,
        gm.ktruss_hairball_count,
    ) == (0, 0, 0, 0, 0)

    con = duckdb.connect(":memory:")
    try:
        expr_def = truth_resolution._strip_pfx_uid_sql("u")
        expr_low = truth_resolution._strip_pfx_uid_sql("u", lower_pfx=True)
        assert con.execute(f"SELECT {expr_def} FROM (VALUES ('CRM:1')) t(u)").fetchone() == ("CRM:1",)
        assert con.execute(f"SELECT {expr_low} FROM (VALUES ('CRM:1')) t(u)").fetchone() == ("crm:1",)
    finally:
        con.close()


def test_truth_resolution_extra_sources_and_clusters_prefixed() -> None:
    """Cover _extra_known_sources 1-vs-2 information_schema tables and _clusters_fully_source_prefixed False."""
    from fused_engine.cluster.metrics import truth_resolution

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE norm_alpha (unique_id VARCHAR)")
        assert truth_resolution._extra_known_sources(con, None) == (["alpha"], False)
        con.execute("CREATE TABLE norm_beta (unique_id VARCHAR)")
        assert truth_resolution._extra_known_sources(con, None) == (["alpha", "beta", "delta"], True)

        con.execute(
            "CREATE TABLE cl_nopfx (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO cl_nopfx VALUES ('c1','1')"
        )
        assert (
            truth_resolution._clusters_fully_source_prefixed(
                con, "cl_nopfx", "unique_id", "SELECT 'alpha' AS s", cfg=None
            )
            is False
        )
    finally:
        con.close()


def test_truth_resolution_summarize_and_cardinality_boundaries() -> None:
    """Cover summarize_cluster_sizes empty/'id' table and verify_truth_cluster_cardinality boundary/fallback."""
    from fused_engine.cluster.metrics import truth_resolution

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE cl_emp (cluster_id VARCHAR, id VARCHAR)")
        assert truth_resolution.summarize_cluster_sizes(con, "cl_emp") == {
            "total_clusters": 0,
            "singletons": 0,
            "multi_record_clusters": 0,
            "max_cluster_size": 0,
            "total_records": 0,
            "size_histogram": {},
        }
        con.execute("INSERT INTO cl_emp VALUES ('c1', '1'), ('c1', '2'), ('c2', '3')")
        assert truth_resolution.summarize_cluster_sizes(con, "cl_emp")["total_records"] == 3

        con.execute(
            "CREATE TABLE tr_both (unique_id VARCHAR, __fuse_truth_cluster VARCHAR, cluster VARCHAR); "
            "INSERT INTO tr_both VALUES ('1', 'x1', 'c1'), ('2', 'x2', 'c1'), ('3', 'x3', 'c1');"
        )
        assert truth_resolution.verify_truth_cluster_cardinality(con, "tr_both", truth_col="cluster", max_pairs=3) == 3
        assert (
            truth_resolution.verify_truth_cluster_cardinality(
                con, "tr_both", truth_col="cluster", link_type="link_only"
            )
            == 0
        )
    finally:
        con.close()


def test_truth_resolution_native_colon_peer_and_preferred_uid(tmp_path: Path) -> None:
    """Cover _has_native_src_colon_pks peer_ident, _preferred_pair_uid, _src_table_candidates, and _resolve_single_truth_entry."""
    from fused_engine.cluster.metrics import truth_resolution

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE tr_p (source_dataset VARCHAR, unique_id VARCHAR); INSERT INTO tr_p VALUES ('a', '1'); "
            "CREATE TABLE peer_dbl (unique_id VARCHAR); INSERT INTO peer_dbl VALUES ('a:a:1');"
        )
        assert (
            truth_resolution._has_native_src_colon_pks(
                con, "tr_p", "unique_id", "source_dataset", None, peer_ident="peer_dbl", q_peer_uid="unique_id"
            )
            is True
        )
        assert truth_resolution._has_native_src_colon_pks(con, "tr_p", "unique_id", "source_dataset", None) is False
    finally:
        con.close()

    assert (
        truth_resolution._preferred_pair_uid(
            {"sources": [{"unique_id_col": "u1"}, {"unique_id_col": "u2"}], "unique_id_column_name": "fb_uid"}
        )
        == "fb_uid"
    )
    assert truth_resolution._src_table_candidates({"name": "", "table": "my_t", "alias": "al"}) == (
        "my_t",
        ["norm_my_t", "src_my_t", "my_t", "norm_al", "src_al", "al"],
    )

    with ProjectStore(tmp_path / "tr_single_ms") as store:
        store.initialize_layout("TrSingleMs")
        cfg: dict[str, Any] = {
            "link_mode": "link_and_dedupe",
            "sources": [
                {"name": "src_alpha", "table": "src_alpha", "truth_col": "alpha_gt"},
                {"name": "beta", "table": "src_beta"},
            ],
        }
        store.write_config(cfg)
        con = duckdb.connect(":memory:")
        try:
            con.execute(
                "CREATE TABLE src_alpha (unique_id BIGINT, alpha_gt VARCHAR); "
                "CREATE TABLE src_beta (unique_id BIGINT, name VARCHAR);"
            )
            hit = resolve_truth_table_and_col(con, store, cfg=None)
            assert hit == ("_fuse_multi_truth", "unique_id", "cluster")
            assert (
                truth_resolution._shared_multi_truth_col([("a", "ta", "id", "c1"), ("b", "tb", "id", "c2")])
                == "cluster"
            )
            con.execute("DROP TABLE src_alpha")
            assert resolve_truth_table_and_col(con, store, cfg=cfg) is None
        finally:
            con.close()
