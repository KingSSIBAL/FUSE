"""Unit tests for bounded cluster-page edge queries in outputs_clusters."""

from __future__ import annotations

from typing import Any

import pytest

from fused_engine.api.routers.outputs_clusters import list_clusters
from fused_engine.api.routers.outputs_clusters import queries as queries_mod
from fused_engine.storage.store import ProjectStore


class _RecordingCursor:
    def __init__(self, inner: Any, calls: list[tuple[str, Any]]) -> None:
        self._inner = inner
        self._calls = calls

    def execute(self, sql: str, params: Any = None) -> Any:
        self._calls.append((sql, params))
        return self._inner.execute(sql) if params is None else self._inner.execute(sql, params)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _seed_clusters_and_pairs(store: ProjectStore) -> None:
    con = store.get_duckdb_connection()
    store.write_config({**store.read_config(), "hairball_cutoff": 500, "match_weight_threshold": 0.0})
    con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR)")
    con.execute(
        "CREATE TABLE scored_pairs "
        "(unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
    )


def test_list_clusters_bypasses_edge_fetchall_when_all_page_clusters_exceed_ktruss_edge_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized clusters (edges > MAX_KTRUSS_EDGES) bypass edge fetchall() and report bounded hairball diagnostics."""
    with ProjectStore.open_project(":memory:", project_name="TopoBoundOnly", hydrate=False) as store:
        _seed_clusters_and_pairs(store)
        con = store.get_duckdb_connection()
        con.executemany("INSERT INTO clusters VALUES (?, ?)", [("c_big", f"b{i}") for i in range(4)])
        big_pairs = [(f"b{i}", f"b{j}", 5.0, 0.96) for i in range(4) for j in range(i + 1, 4)]  # 6 edges
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?)", big_pairs)

        recorded: list[tuple[str, Any]] = []
        orig_cursor = store.get_duckdb_cursor
        monkeypatch.setattr(store, "get_duckdb_cursor", lambda: _RecordingCursor(orig_cursor(), recorded))
        monkeypatch.setattr(queries_mod, "MAX_KTRUSS_EDGES", 3)

        items = list_clusters(limit=50, store=store)
        assert len(items) == 1
        row = items[0]
        assert row.cluster_id == "c_big"
        assert row.is_oversized_hairball is False
        assert row.is_ktruss_hairball is True
        assert row.maxst_bottleneck_confidence == pytest.approx(0.0)

        count_queries = [q for q, _ in recorded if "COUNT(*)::BIGINT" in q and "GROUP BY m1.cid" in q]
        edge_fetch_queries = [q for q, _ in recorded if "WITH page_members AS" in q and "GROUP BY m1.cid" not in q]
        assert len(count_queries) == 1
        assert edge_fetch_queries == []


def test_list_clusters_fetches_only_bounded_clusters_and_skips_oversized_and_zero_edge_clusters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed page fetches edges exclusively for bounded non-empty clusters while excluding oversized and zero-edge ones."""
    with ProjectStore.open_project(":memory:", project_name="TopoBoundMixed", hydrate=False) as store:
        _seed_clusters_and_pairs(store)
        con = store.get_duckdb_connection()
        con.executemany(
            "INSERT INTO clusters VALUES (?, ?)",
            [
                *[("c_big", f"b{i}") for i in range(4)],
                *[("c_small", f"s{i}") for i in range(3)],
                ("c_zero", "z0"),
                ("c_zero", "z1"),
            ],
        )
        big_pairs = [(f"b{i}", f"b{j}", 5.0, 0.96) for i in range(4) for j in range(i + 1, 4)]  # 6 edges (> 3)
        small_pairs = [("s0", "s1", 4.0, 0.95), ("s1", "s2", 4.0, 0.95), ("s0", "s2", 4.0, 0.95)]  # 3 edges (<= 3)
        below_thresh = [("z0", "z1", -5.0, 0.03)]  # filtered out by threshold=0.0
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?)", [*big_pairs, *small_pairs, *below_thresh])

        recorded: list[tuple[str, Any]] = []
        orig_cursor = store.get_duckdb_cursor
        monkeypatch.setattr(store, "get_duckdb_cursor", lambda: _RecordingCursor(orig_cursor(), recorded))
        monkeypatch.setattr(queries_mod, "MAX_KTRUSS_EDGES", 3)

        by_id = {c.cluster_id: c for c in list_clusters(limit=50, store=store)}
        assert set(by_id) == {"c_big", "c_small", "c_zero"}

        assert by_id["c_big"].is_ktruss_hairball is True
        assert by_id["c_big"].maxst_bottleneck_confidence == pytest.approx(0.0)
        assert by_id["c_small"].is_ktruss_hairball is False
        assert by_id["c_small"].maxst_bottleneck_confidence == pytest.approx(0.95)
        assert by_id["c_zero"].is_ktruss_hairball is False

        edge_fetches = [(q, p) for q, p in recorded if "WITH page_members AS" in q and "GROUP BY m1.cid" not in q]
        assert len(edge_fetches) == 1
        assert edge_fetches[0][1][0] == ["c_small"]


def test_list_clusters_edge_bound_exact_boundary_and_single_edge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact MAX_KTRUSS_EDGES boundary (== fetched, +1 oversized), 1-edge fetch, and NULL match_probability fallback."""
    with ProjectStore.open_project(":memory:", project_name="TopoBoundExact", hydrate=False) as store:
        _seed_clusters_and_pairs(store)
        con = store.get_duckdb_connection()
        con.executemany(
            "INSERT INTO clusters VALUES (?, ?)",
            [
                *[("c_over", f"o{i}") for i in range(4)],
                *[("c_exact", f"e{i}") for i in range(3)],
                ("c_one", "n0"),
                ("c_one", "n1"),
                ("c_zero", "z0"),
                ("c_zero", "z1"),
            ],
        )
        # c_over: 4 edges (> 3), c_exact: 3 edges (== 3), c_one: 1 edge (NULL match_probability -> weight 0.0 -> 0.5), c_zero: 0 edges
        con.executemany(
            "INSERT INTO scored_pairs VALUES (?, ?, ?, ?)",
            [
                ("o0", "o1", 4.0, 0.9),
                ("o1", "o2", 4.0, 0.9),
                ("o2", "o3", 4.0, 0.9),
                ("o0", "o3", 4.0, 0.9),
                ("e0", "e1", 3.0, 0.8),
                ("e1", "e2", 3.0, 0.8),
                ("e0", "e2", 3.0, 0.8),
                ("n0", "n1", 0.0, None),
            ],
        )

        recorded: list[tuple[str, Any]] = []
        orig_cursor = store.get_duckdb_cursor
        monkeypatch.setattr(store, "get_duckdb_cursor", lambda: _RecordingCursor(orig_cursor(), recorded))
        monkeypatch.setattr(queries_mod, "MAX_KTRUSS_EDGES", 3)

        by_id = {c.cluster_id: c for c in list_clusters(limit=50, store=store)}
        assert set(by_id) == {"c_over", "c_exact", "c_one", "c_zero"}
        assert by_id["c_over"].is_ktruss_hairball is True
        assert by_id["c_over"].maxst_bottleneck_confidence == pytest.approx(0.0)
        assert by_id["c_exact"].is_ktruss_hairball is False
        assert by_id["c_exact"].maxst_bottleneck_confidence == pytest.approx(0.8)
        assert by_id["c_one"].is_ktruss_hairball is False
        assert by_id["c_one"].maxst_bottleneck_confidence == pytest.approx(0.5)
        assert by_id["c_zero"].is_ktruss_hairball is False
        assert by_id["c_zero"].maxst_bottleneck_confidence == pytest.approx(0.0)

        edge_fetches = [(q, p) for q, p in recorded if "WITH page_members AS" in q and "GROUP BY m1.cid" not in q]
        assert len(edge_fetches) == 1
        assert edge_fetches[0][1][0] == ["c_exact", "c_one"]
