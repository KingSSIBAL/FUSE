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
