"""Unit tests for ProjectStore Parquet view hydration, YAML sync, active tmp preservation, and bundled extension guards."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import duckdb
import portalocker
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

import fused_engine.storage.models as mdl
import fused_engine.storage.store as store_mod
from fused_engine.app import FuseProblemError
from fused_engine.storage.store import ProjectLockError, ProjectStore

if TYPE_CHECKING:
    from pathlib import Path


def test_a08_reopen_view_hydration_f03_atomic_parquet_and_g03_yaml(tmp_path: Path) -> None:
    """Verify A-08 reopen Parquet view hydration, F-03 ZSTD atomic Parquet write, and G-03 project.yaml sync."""
    proj_dir = tmp_path / "hydrate_proj"
    with ProjectStore.open_project(proj_dir) as s1:
        spq = s1.sources_dir / "cust.parquet"
        assert s1.write_parquet_atomic("SELECT 1 AS unique_id, 'Alice' AS fn", spq, mount_view_as="src_cust") == 1
        assert pq.read_metadata(spq).row_group(0).column(0).compression == "ZSTD"

        fpq = s1.cache_dir / "fail.parquet"
        with patch("fused_engine.sqlutil.replace_atomic", side_effect=RuntimeError("swap_err")), pytest.raises(RuntimeError, match="swap_err"):
            s1.write_parquet_atomic("SELECT 1 AS a", fpq)
        assert not fpq.with_suffix(".parquet.tmp").exists()

        for h, w in (("aaaa", 9.0), ("zzzz", -5.0)):
            d = s1.pairs_dir / h / "scored" / "v1"
            d.mkdir(parents=True)
            pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [w]}), d / "c.parquet")
        (s1.cache_dir / "orphan.part.parquet").write_bytes(b"partial")
        s1.update_table_count("clusters", 99)
        s1.update_table_count("scored_pairs", 88)
        s1.write_config({**s1.read_config(), "name": "HydratedProj", "active_blocking_hash": "aaaa"})
        assert not (proj_dir / "project.yaml").exists()

    with ProjectStore.open_project(proj_dir) as s2:
        assert s2.read_config()["name"] == "HydratedProj"
        con = s2.get_duckdb_connection()
        assert not (s2.cache_dir / "orphan.part.parquet").exists()
        assert con.execute("SELECT __row, unique_id, fn FROM src_cust").fetchone() == (1, 1, "Alice")
        assert con.execute("SELECT match_weight FROM scored_pairs").fetchone() == (9.0,)
        assert s2.get_table_count("clusters") is None
        assert s2.get_table_count("scored_pairs") is None
        s2.update_table_count("scored_pairs", 77)
        s2.hydrate_views(con)
        assert s2.get_table_count("scored_pairs") is None
        assert "scored_pairs" not in s2.get_table_counts()

    yf = tmp_path / "p.yaml"
    store_mod.atomic_write_yaml(yf, {"name": "ok"})
    with patch("fused_engine.storage.store.replace_atomic", side_effect=RuntimeError("yaml_err")), pytest.raises(RuntimeError, match="yaml_err"):
        store_mod.atomic_write_yaml(yf, {"name": "no"})
    assert list(tmp_path.glob("*.tmp*")) == []


def test_bundled_duckdb_extension_missing_and_abi_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify load_bundled_extensions surfaces DUCKDB_EXTENSION_MISSING and DUCKDB_EXTENSION_ABI_MISMATCH under FUSED_APPDIR."""
    res_d = tmp_path / "fake_app" / "resources"
    monkeypatch.setenv("FUSED_APPDIR", str(tmp_path / "fake_app"))
    monkeypatch.setenv("FUSE_RESOURCES_DIR", str(res_d))
    monkeypatch.setattr(store_mod, "__file__", str(tmp_path / "x" / "y" / "z" / "w" / "store.py"))
    assert store_mod._find_bundled_extension_dir() is None
    mc = duckdb.connect(":memory:")
    try:
        with pytest.raises(FuseProblemError) as miss_exc:
            store_mod.load_bundled_extensions(mc)
        assert miss_exc.value.code == "DUCKDB_EXTENSION_MISSING"

        ext_dir = res_d / "duckdb_extensions" / f"v{duckdb.__version__}" / "windows_amd64"
        ext_dir.mkdir(parents=True)
        (ext_dir / "excel.duckdb_extension").write_bytes(b"partial_bundle")
        assert store_mod._find_bundled_extension_dir() == ext_dir
        with pytest.raises(FuseProblemError) as part_exc:
            store_mod.load_bundled_extensions(mc)
        assert part_exc.value.code == "DUCKDB_EXTENSION_MISSING"
        assert "splink_udfs.duckdb_extension" in part_exc.value.detail

        (ext_dir / "splink_udfs.duckdb_extension").write_bytes(b"corrupt_binary")
        with pytest.raises(FuseProblemError) as abi_exc:
            store_mod.load_bundled_extensions(mc)
        assert abi_exc.value.code == "DUCKDB_EXTENSION_ABI_MISMATCH"
    finally:
        mc.close()


def test_reopen_yaml_sync_and_prelock_mkdir(tmp_path: Path) -> None:
    """Verify SQLite meta.draft_config_json is never clobbered by project.yaml, legacy project.yaml migrates once when empty, and initialize_layout locks before mkdir."""
    proj_dir = tmp_path / "yaml_sync_proj"
    with ProjectStore.open_project(proj_dir, project_name="Initial Name") as s1:
        cfg = s1.read_config()
        assert cfg["name"] == "Initial Name"
        assert "calibration" in cfg
        assert not (proj_dir / "project.yaml").exists()

    edited = {k: v for k, v in cfg.items() if k != "calibration"}
    edited["name"] = "Disk Edited Name"
    edited["description"] = "Edited offline"
    (proj_dir / "project.yaml").write_text(yaml.safe_dump(edited, sort_keys=False), encoding="utf-8")

    with ProjectStore.open_project(proj_dir) as s2:
        assert s2.read_config()["name"] == "Initial Name"
        assert s2.read_config()["description"] == ""
        assert "calibration" in s2.read_config()
        with s2.get_sqlite_session() as sess:
            meta = sess.get(mdl.Meta, 1)
            assert meta is not None
            assert meta.draft_config_json["name"] == "Initial Name"
            meta.draft_config_json = {}
            sess.add(meta)

    with ProjectStore.open_project(proj_dir) as s3:
        assert s3.read_config()["name"] == "Disk Edited Name"
        assert s3.read_config()["description"] == "Edited offline"
        assert "calibration" in s3.read_config()

    (proj_dir / "project.yaml").write_text(yaml.safe_dump({**edited, "name": "Ignored Second Edit"}, sort_keys=False), encoding="utf-8")
    with ProjectStore.open_project(proj_dir) as s4:
        assert s4.read_config()["name"] == "Disk Edited Name"

    legacy_new = tmp_path / "legacy_yaml_only"
    legacy_new.mkdir()
    (legacy_new / "project.yaml").write_text(yaml.safe_dump({"name": "Legacy Migrated", "link_mode": "link_only"}, sort_keys=False), encoding="utf-8")
    with ProjectStore.open_project(legacy_new) as s_leg:
        assert s_leg.read_config()["name"] == "Legacy Migrated"
        assert s_leg.read_config()["link_mode"] == "link_only"
        assert "calibration" in s_leg.read_config()

    locked_dir = tmp_path / "locked_before_init"
    locked_dir.mkdir()
    ext_lock = portalocker.Lock(str(locked_dir / ".fuse.lock"), mode="a+", flags=portalocker.LOCK_EX | portalocker.LOCK_NB)
    ext_lock.acquire(fail_when_locked=True)
    try:
        st = ProjectStore(locked_dir)
        with pytest.raises(ProjectLockError):
            st.initialize_layout("Should Fail")
        for sub in ("sources", "cache", "temp", "pairs", "models", "libraries", "exports", "logs"):
            assert not (locked_dir / sub).exists()
    finally:
        ext_lock.release()


def test_hydrate_views_drops_stale_tables_for_missing_clusters_and_scored_pairs(tmp_path: Path) -> None:
    """Verify _hydrate_cache and _hydrate_pairs drop stale materialized TABLEs when no matching Parquet exists."""
    proj_dir = tmp_path / "stale_table_proj"
    with ProjectStore.open_project(proj_dir, project_name="Stale Table Test") as store:
        con = store.get_duckdb_connection()
        con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'u1')")
        con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('u1', 'u2', 1.0)")

        store_mod.hydrate_views(store)

        remaining = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='main' AND table_name IN ('clusters', 'scored_pairs')").fetchall()}
        assert remaining == set()


def test_inmemory_write_parquet_atomic_overwrites_view_including_self_referential() -> None:
    """Verify write_parquet_atomic overwrites an existing DuckDB VIEW (including self-referential query) in an in-memory ProjectStore."""
    with ProjectStore.open_project(":memory:", project_name="InMem View", hydrate=False) as store:
        con = store.get_duckdb_connection()
        con.execute("CREATE VIEW tgt_view AS SELECT 1 AS id, 10 AS val UNION ALL SELECT 2 AS id, 20 AS val")

        rows = store.write_parquet_atomic("SELECT id, val + 5 AS val FROM tgt_view", "ignored.parquet", mount_view_as="tgt_view")
        assert rows == 2
        assert store.get_table_count("tgt_view") == 2
        assert con.execute("SELECT id, val FROM tgt_view ORDER BY id").fetchall() == [(1, 15), (2, 25)]
        rel_type = con.execute("SELECT table_type FROM information_schema.tables WHERE table_schema='main' AND table_name='tgt_view'").fetchone()
        assert rel_type == ("BASE TABLE",)
        leftover_tmps = con.execute("SELECT table_name FROM duckdb_tables() WHERE temporary AND table_name LIKE '__fuse_tmp_%'").fetchall()
        assert leftover_tmps == []


def test_hydrate_views_preserves_active_tmp_parquet_and_phonetic_udfs_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify hydrate_views keeps active staging *.tmp_*.parquet files and register_phonetic_udfs disables network loads."""
    proj_dir = tmp_path / "active_tmp_proj"
    with ProjectStore.open_project(proj_dir) as st:
        con = st.get_duckdb_connection()
        active_tmp = st.cache_dir / "clusters_v2.tmp_deadbeef.parquet"
        orphan_pair_tmp = st.pairs_dir / "abcd" / "scored" / "v1" / "part.tmp_12345678.parquet"
        orphan_pair_tmp.parent.mkdir(parents=True, exist_ok=True)
        active_tmp.write_bytes(b"in_flight")
        orphan_pair_tmp.write_bytes(b"in_flight_pair")

        mounted = st.hydrate_views(con)
        st.clean_orphan_spills()
        assert active_tmp.is_file()
        assert orphan_pair_tmp.is_file()
        assert not any("tmp_" in m for m in mounted)

    with ProjectStore.open_project(proj_dir) as st2:
        assert not (st2.cache_dir / "clusters_v2.tmp_deadbeef.parquet").exists()
        assert not (st2.pairs_dir / "abcd" / "scored" / "v1" / "part.tmp_12345678.parquet").exists()

    executed: list[str] = []
    find_calls = 0

    def _fake_find() -> Path | None:
        nonlocal find_calls
        find_calls += 1
        return None

    monkeypatch.setattr(store_mod, "_find_bundled_extension_dir", _fake_find)
    raw_con = duckdb.connect(":memory:")
    try:
        orig_exec: Any = raw_con.execute

        class _ConProxy:
            def execute(self, sql: str, *a: Any, **kw: Any) -> Any:
                executed.append(sql)
                return orig_exec(sql, *a, **kw)

            def __getattr__(self, name: str) -> Any:
                return getattr(raw_con, name)

        proxy: Any = _ConProxy()
        store_mod.register_phonetic_udfs(proxy)
        flags = dict(raw_con.execute("SELECT name, value FROM duckdb_settings() WHERE name IN ('autoinstall_known_extensions', 'autoload_known_extensions')").fetchall())
        assert flags == {"autoinstall_known_extensions": "false", "autoload_known_extensions": "false"}
        assert not any("LOAD splink_udfs" in s for s in executed)
        assert find_calls == 1
    finally:
        raw_con.close()

    monkeypatch.undo()
    bundled_con = duckdb.connect(":memory:")
    try:
        store_mod.register_phonetic_udfs(bundled_con)
        assert bundled_con.execute("SELECT double_metaphone('Smith'), soundex('Smith')").fetchone() == (["SM0", "XMT"], "S530")
    finally:
        bundled_con.close()


@pytest.mark.parametrize(("disk_ver", "active_ver"), [("v0001", "v1"), ("v1", "v0001")])
def test_hydrate_views_matches_padded_and_unpadded_model_versions(disk_ver: str, active_ver: str, tmp_path: Path) -> None:
    """Verify _hydrate_cache and _hydrate_pairs resolve v1 <-> v0001 version padding in both directions on reopen."""
    proj_dir = tmp_path / f"pad_{disk_ver}_{active_ver}"
    with ProjectStore.open_project(proj_dir) as s1:
        cpq = s1.cache_dir / f"clusters_{disk_ver}.parquet"
        assert s1.write_parquet_atomic("SELECT 'c1' AS cluster_id, '1' AS unique_id", cpq, mount_view_as=f"clusters_{disk_ver}") == 1
        assert f"clusters_{disk_ver}" in s1.hydrated_views
        sdir = s1.pairs_dir / "h1" / "scored" / disk_ver
        sdir.mkdir(parents=True)
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [4.5]}), sdir / "part.parquet")
        s1.write_config({**s1.read_config(), "active_model_version": active_ver, "active_blocking_hash": "h1"})

    with ProjectStore.open_project(proj_dir) as s2:
        con = s2.get_duckdb_connection()
        assert con.execute("SELECT cluster_id, unique_id FROM clusters").fetchone() == ("c1", "1")
        assert con.execute("SELECT match_weight FROM scored_pairs").fetchone() == (4.5,)
