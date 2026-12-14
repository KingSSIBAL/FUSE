"""Unit tests for ProjectStore Parquet view hydration, YAML sync, active tmp preservation, and bundled extension guards."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import duckdb
import portalocker
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

import fused_engine.storage.duckdb_runtime as duckdb_rt
import fused_engine.storage.models as mdl
import fused_engine.storage.pair_discovery as pair_disc
import fused_engine.storage.store as store_mod
import fused_engine.storage.view_hydration as view_hyd
from fused_engine.app import FuseProblemError
from fused_engine.storage.store import ProjectLockError, ProjectStore


def test_a08_reopen_view_hydration_f03_atomic_parquet_and_g03_yaml(tmp_path: Path) -> None:
    """Verify A-08 reopen Parquet view hydration, F-03 ZSTD atomic Parquet write, and G-03 project.yaml sync."""
    proj_dir = tmp_path / "hydrate_proj"
    with ProjectStore.open_project(proj_dir) as s1:
        spq = s1.sources_dir / "cust.parquet"
        assert s1.write_parquet_atomic("SELECT 1 AS unique_id, 'Alice' AS fn", spq, mount_view_as="src_cust") == 1
        assert pq.read_metadata(spq).row_group(0).column(0).compression == "ZSTD"

        fpq = s1.cache_dir / "fail.parquet"
        with (
            patch("fused_engine.sqlutil.replace_atomic", side_effect=RuntimeError("swap_err")),
            pytest.raises(RuntimeError, match="swap_err"),
        ):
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


def test_bundled_duckdb_extension_missing_and_abi_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify load_bundled_extensions surfaces DUCKDB_EXTENSION_MISSING and DUCKDB_EXTENSION_ABI_MISMATCH under FUSED_APPDIR."""
    monkeypatch.setattr(duckdb_rt, "duckdb_platform_dir", lambda: "windows_amd64")
    monkeypatch.setattr(store_mod, "duckdb_platform_dir", lambda: "windows_amd64")
    res_d = tmp_path / "fake_app" / "resources"
    monkeypatch.setenv("FUSED_APPDIR", str(tmp_path / "fake_app"))
    monkeypatch.setenv("FUSE_RESOURCES_DIR", str(res_d))
    monkeypatch.setattr(duckdb_rt, "__file__", str(tmp_path / "x" / "y" / "z" / "w" / "duckdb_runtime.py"))
    assert store_mod._find_bundled_extension_dir() is None
    mc = duckdb.connect(":memory:")
    try:
        with pytest.raises(FuseProblemError) as miss_exc:
            store_mod.load_bundled_extensions(mc)
        assert miss_exc.value.code == "DUCKDB_EXTENSION_MISSING"

        ext_dir = res_d / "duckdb_extensions" / f"v{duckdb.__version__}" / store_mod.duckdb_platform_dir()
        ext_dir.mkdir(parents=True)
        (ext_dir / "excel.duckdb_extension").write_bytes(b"partial_bundle")
        assert store_mod._find_bundled_extension_dir() == ext_dir
        with pytest.raises(FuseProblemError) as part_exc:
            store_mod.load_bundled_extensions(mc)
        assert part_exc.value.code == "DUCKDB_EXTENSION_MISSING"
        assert "splink_udfs.duckdb_extension" in part_exc.value.detail

        (ext_dir / "splink_udfs.duckdb_extension").write_bytes(b"corrupt_binary")
        executed: list[str] = []
        orig_exec: Any = mc.execute

        class _LoadSpyCon:
            def execute(self, sql: str, *a: Any, **kw: Any) -> Any:
                executed.append(sql)
                return orig_exec(sql, *a, **kw)

        spy_con: Any = _LoadSpyCon()
        with pytest.raises(FuseProblemError) as csum_exc:
            store_mod.load_bundled_extensions(spy_con)
        assert csum_exc.value.code == "DUCKDB_EXTENSION_CHECKSUM_MISMATCH"
        assert executed == []

        pinned_override = {
            **duckdb_rt.BUNDLED_EXTENSION_SHA256,
            (duckdb.__version__, store_mod.duckdb_platform_dir(), "splink_udfs.duckdb_extension"): hashlib.sha256(
                b"corrupt_binary"
            ).hexdigest(),
        }
        monkeypatch.setattr(duckdb_rt, "BUNDLED_EXTENSION_SHA256", pinned_override)
        with pytest.raises(FuseProblemError) as abi_exc:
            store_mod.load_bundled_extensions(spy_con)
        assert abi_exc.value.code == "DUCKDB_EXTENSION_ABI_MISMATCH"
        assert len(executed) == 1
        assert "LOAD " in executed[0]
    finally:
        mc.close()


def _make_accepting_con() -> tuple[list[str], Any]:
    loads: list[str] = []

    class _AcceptingCon:
        def execute(self, sql: str, *_a: Any, **_kw: Any) -> Any:
            loads.append(sql)
            return None

    return loads, _AcceptingCon()


def test_bundled_extension_sha256_tampered_and_unpinned_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify tampered extensions and unpinned FUSED_APPDIR/resources extensions fail closed before LOAD."""
    monkeypatch.setattr(duckdb_rt, "__file__", str(tmp_path / "a" / "b" / "c" / "d" / "duckdb_runtime.py"))
    monkeypatch.setattr(duckdb_rt, "resolve_resources_dir", lambda: tmp_path / "empty_res")
    loads, accept_con = _make_accepting_con()

    # 1. Tampered bundled extension under FUSED_APPDIR fails SHA-256 BEFORE LOAD even on an accepting connection.
    app_root = tmp_path / "tampered_app"
    app_ext = app_root / "resources" / "duckdb_extensions" / f"v{duckdb.__version__}" / "windows_amd64"
    app_ext.mkdir(parents=True)
    (app_ext / "splink_udfs.duckdb_extension").write_bytes(b"tampered_bytes")
    (app_ext / "excel.duckdb_extension").write_bytes(b"tampered_excel")
    monkeypatch.setenv("FUSED_APPDIR", str(app_root))
    monkeypatch.setattr(duckdb_rt, "duckdb_platform_dir", lambda: "windows_amd64")
    with pytest.raises(FuseProblemError) as tam_exc:
        duckdb_rt.load_bundled_extensions(accept_con)
    assert tam_exc.value.code == "DUCKDB_EXTENSION_CHECKSUM_MISMATCH"
    assert loads == []

    # 2. Unpinned non-Windows platform under FUSED_APPDIR fails closed with DUCKDB_EXTENSION_UNPINNED before LOAD.
    linux_app = tmp_path / "linux_app"
    linux_app_ext = linux_app / "resources" / "duckdb_extensions" / f"v{duckdb.__version__}" / "linux_amd64"
    linux_app_ext.mkdir(parents=True)
    (linux_app_ext / "splink_udfs.duckdb_extension").write_bytes(b"linux_ext")
    monkeypatch.setenv("FUSED_APPDIR", str(linux_app))
    monkeypatch.setattr(duckdb_rt, "duckdb_platform_dir", lambda: "linux_amd64")
    with pytest.raises(FuseProblemError) as unp_app_exc:
        duckdb_rt.load_bundled_extensions(accept_con)
    assert unp_app_exc.value.code == "DUCKDB_EXTENSION_UNPINNED"
    assert loads == []

    # 3. Unpinned non-Windows platform under repo resources/ (not FUSE_DUCKDB_EXTENSIONS_DIR) fails closed.
    monkeypatch.delenv("FUSED_APPDIR", raising=False)
    monkeypatch.delenv("FUSE_DUCKDB_EXTENSIONS_DIR", raising=False)
    res_root = tmp_path / "repo_res"
    linux_res_ext = res_root / "duckdb_extensions" / f"v{duckdb.__version__}" / "linux_amd64"
    linux_res_ext.mkdir(parents=True)
    (linux_res_ext / "splink_udfs.duckdb_extension").write_bytes(b"linux_ext")
    monkeypatch.setattr(duckdb_rt, "resolve_resources_dir", lambda: res_root)
    with pytest.raises(FuseProblemError) as unp_res_exc:
        duckdb_rt.load_bundled_extensions(accept_con)
    assert unp_res_exc.value.code == "DUCKDB_EXTENSION_UNPINNED"
    assert loads == []


def test_bundled_extension_sha256_env_ci_fallback_and_windows_unpinned_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify FUSE_DUCKDB_EXTENSIONS_DIR allows unpinned non-Windows CI fallback but rejects unpinned Windows."""
    monkeypatch.setattr(duckdb_rt, "__file__", str(tmp_path / "a" / "b" / "c" / "d" / "duckdb_runtime.py"))
    monkeypatch.setattr(duckdb_rt, "resolve_resources_dir", lambda: tmp_path / "empty_res")
    monkeypatch.delenv("FUSED_APPDIR", raising=False)
    loads, accept_con = _make_accepting_con()

    env_ci = tmp_path / "ci_linux_ext"
    env_ci_dir = env_ci / f"v{duckdb.__version__}" / "linux_amd64"
    env_ci_dir.mkdir(parents=True)
    (env_ci_dir / "splink_udfs.duckdb_extension").write_bytes(b"ci_linux_ext")
    monkeypatch.setattr(duckdb_rt, "duckdb_platform_dir", lambda: "linux_amd64")
    monkeypatch.setenv("FUSE_DUCKDB_EXTENSIONS_DIR", str(env_ci))
    duckdb_rt.load_bundled_extensions(accept_con)
    assert len(loads) == 1
    assert "splink_udfs.duckdb_extension" in loads[0]

    loads.clear()
    monkeypatch.setattr(duckdb_rt, "duckdb_platform_dir", lambda: "windows_amd64")
    monkeypatch.setattr(duckdb_rt, "BUNDLED_EXTENSION_SHA256", {})
    env_win = tmp_path / "ci_win_ext"
    env_win_dir = env_win / f"v{duckdb.__version__}" / "windows_amd64"
    env_win_dir.mkdir(parents=True)
    (env_win_dir / "splink_udfs.duckdb_extension").write_bytes(b"unpinned_win")
    monkeypatch.setenv("FUSE_DUCKDB_EXTENSIONS_DIR", str(env_win))
    with pytest.raises(FuseProblemError) as unp_win_exc:
        duckdb_rt.load_bundled_extensions(accept_con)
    assert unp_win_exc.value.code == "DUCKDB_EXTENSION_UNPINNED"
    assert loads == []


def test_clean_orphan_spills_sweeps_non_parquet_tmp_part_and_models_orphans(tmp_path: Path) -> None:
    """Verify clean_orphan_spills sweeps *.tmp, *.part, and *.tmp_* across all artifact dirs while preserving SQLite, lock, and protected outputs."""
    from fused_engine.storage.models import Job, JobCheckpoint

    proj_dir = tmp_path / "sigkill_orphans"
    with ProjectStore.open_project(proj_dir, hydrate=False) as st:
        with st.uow() as sess:
            sess.add(Job(id="j_run", kind="predict", status="running"))
            sess.add(
                JobCheckpoint(
                    job_id="j_run",
                    step="chunk",
                    chunk_key="0",
                    status="done",
                    output_path="pairs/abc/protected.tmp",
                    row_count=1,
                    duration_ms=1,
                )
            )
        orphans = [
            st.project_dir / "manifest.json.tmp",
            st.sources_dir / "people.parquet.tmp",
            st.cache_dir / ".norm_people.deadbeef.tmp",
            st.pairs_dir / "abc" / "pool" / ".review_pool_v1.parquet.deadbeef.tmp",
            st.exports_dir / "out.csv.deadbeef.part",
            st.exports_dir / ".sidecar.deadbeef.tmp",
            st.models_dir / ".v1.json.tmp_12345678",
            st.project_dir / "review" / "round_1.tmp_abcd",
        ]
        for path in orphans:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"orphan")
        protected = st.pairs_dir / "abc" / "protected.tmp"
        protected.parent.mkdir(parents=True, exist_ok=True)
        protected.write_bytes(b"keep_ckpt")
        sqlite_guard = st.project_dir / "project.sqlite.tmp"
        sqlite_guard.write_bytes(b"sqlite_guard")
        healthy_model = st.models_dir / "v1.json"
        healthy_model.write_text('{"ok": true}', encoding="utf-8")

    with ProjectStore.open_project(proj_dir, hydrate=False) as reopened:
        for path in orphans:
            assert not path.exists(), f"Orphan survived clean_orphan_spills: {path}"
        assert (reopened.pairs_dir / "abc" / "protected.tmp").is_file()
        assert (reopened.project_dir / "project.sqlite.tmp").is_file()
        assert (reopened.project_dir / "project.sqlite").is_file()
        assert (reopened.project_dir / ".fuse.lock").is_file()
        assert (reopened.models_dir / "v1.json").is_file()


def test_governor_and_udfs_enforce_hardened_ephemeral_duckdb_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify MemoryGovernor.calibrate_hardware uses open_ephemeral_duckdb and register_phonetic_udfs locks extensions + SHA-256."""
    from fused_engine import sqlutil
    from fused_engine.governor import MemoryGovernor

    observed_settings: list[dict[str, str]] = []
    orig_open = sqlutil.open_ephemeral_duckdb

    def _spy_open(memory_limit: str = "256MB") -> Any:
        con = orig_open(memory_limit=memory_limit)
        rows = con.execute(
            "SELECT name, value FROM duckdb_settings() "
            "WHERE name IN ('allow_community_extensions', 'autoinstall_known_extensions', 'autoload_known_extensions')"
        ).fetchall()
        observed_settings.append({str(k): str(v) for k, v in rows})
        return con

    monkeypatch.setattr(sqlutil, "open_ephemeral_duckdb", _spy_open)
    monkeypatch.setattr(MemoryGovernor, "_cal", None)
    gov = MemoryGovernor(override_mem_limit=512 << 20, override_threads=2)
    cal = gov.calibrate_hardware(sample_pairs=1000, force=True)
    assert cal.pairs_per_sec >= 5_000.0
    assert observed_settings == [
        {
            "allow_community_extensions": "false",
            "autoinstall_known_extensions": "false",
            "autoload_known_extensions": "false",
        }
    ]

    # register_phonetic_udfs locks allow_community_extensions = false and rejects tampered splink_udfs before LOAD.
    tampered_dir = tmp_path / "tampered_udf_ext"
    tampered_dir.mkdir()
    (tampered_dir / "splink_udfs.duckdb_extension").write_bytes(b"tampered_udf")
    monkeypatch.setattr(store_mod, "_find_bundled_extension_dir", lambda: tampered_dir)
    monkeypatch.setattr(duckdb_rt, "duckdb_platform_dir", lambda: "windows_amd64")
    monkeypatch.delenv("FUSED_APPDIR", raising=False)
    raw_con = duckdb.connect(":memory:")
    try:
        with pytest.raises(FuseProblemError) as udf_exc:
            store_mod.register_phonetic_udfs(raw_con)
        assert udf_exc.value.code == "DUCKDB_EXTENSION_CHECKSUM_MISMATCH"
        flags = dict(
            raw_con.execute(
                "SELECT name, value FROM duckdb_settings() "
                "WHERE name IN ('allow_community_extensions', 'autoinstall_known_extensions', 'autoload_known_extensions')"
            ).fetchall()
        )
        assert flags == {
            "allow_community_extensions": "false",
            "autoinstall_known_extensions": "false",
            "autoload_known_extensions": "false",
        }
    finally:
        raw_con.close()


def test_find_bundled_extension_dir_env_fallback_and_appdir_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify FUSE_DUCKDB_EXTENSIONS_DIR fallback works outside FUSED_APPDIR and is ignored under FUSED_APPDIR."""
    fake_file = tmp_path / "a" / "b" / "c" / "d" / "duckdb_runtime.py"
    monkeypatch.setattr(duckdb_rt, "__file__", str(fake_file))
    monkeypatch.setattr(duckdb_rt, "resolve_resources_dir", lambda: tmp_path / "empty_res")
    monkeypatch.delenv("FUSED_APPDIR", raising=False)

    env_root = tmp_path / "ext_cache"
    ver_plat = env_root / f"v{duckdb.__version__}" / store_mod.duckdb_platform_dir()
    ver_plat.mkdir(parents=True)
    (ver_plat / "excel.duckdb_extension").write_bytes(b"stub")
    monkeypatch.setenv("FUSE_DUCKDB_EXTENSIONS_DIR", str(env_root))
    assert store_mod._find_bundled_extension_dir() == ver_plat

    flat_root = tmp_path / "ext_flat"
    flat_root.mkdir()
    (flat_root / "excel.duckdb_extension").write_bytes(b"stub")
    monkeypatch.setenv("FUSE_DUCKDB_EXTENSIONS_DIR", str(flat_root))
    assert store_mod._find_bundled_extension_dir() == flat_root

    monkeypatch.setenv("FUSED_APPDIR", str(tmp_path / "isolated_app"))
    assert store_mod._find_bundled_extension_dir() is None


def test_ensure_excel_extension_verifies_sha256_before_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ensure_excel_extension rejects tampered or unpinned extensions before LOAD and skips LOAD when already loaded."""
    import fused_engine.ingest as ingest_mod
    from fused_engine.ingest import ensure_excel_extension

    loads, accept_con = _make_accepting_con()
    tampered_dir = tmp_path / "tampered_excel_ext"
    tampered_dir.mkdir()
    (tampered_dir / "excel.duckdb_extension").write_bytes(b"tampered_excel_bytes")
    (tampered_dir / "unpinned_ext.duckdb_extension").write_bytes(b"unpinned_bytes")

    monkeypatch.setattr(ingest_mod, "_find_bundled_extension_dir", lambda: tampered_dir)
    monkeypatch.setattr(duckdb_rt, "duckdb_platform_dir", lambda: "windows_amd64")
    monkeypatch.delenv("FUSED_APPDIR", raising=False)

    with pytest.raises(FuseProblemError) as mismatch_exc:
        ensure_excel_extension(accept_con, "excel")
    assert mismatch_exc.value.code == "DUCKDB_EXTENSION_CHECKSUM_MISMATCH"
    assert not any("LOAD " in q for q in loads)

    loads.clear()
    with pytest.raises(FuseProblemError) as unpinned_exc:
        ensure_excel_extension(accept_con, "unpinned_ext")
    assert unpinned_exc.value.code == "DUCKDB_EXTENSION_UNPINNED"
    assert not any("LOAD " in q for q in loads)

    # Already-loaded excel extension short-circuits without touching disk or issuing LOAD.
    loaded_queries: list[str] = []

    class _AlreadyLoadedCon:
        def execute(self, sql: str, _params: Any = None) -> Any:
            loaded_queries.append(sql)

            class _Cur:
                def fetchone(self) -> tuple[bool]:
                    return (True,)

            return _Cur()

    ensure_excel_extension(_AlreadyLoadedCon(), "excel")  # type: ignore[arg-type]
    assert len(loaded_queries) == 1
    assert "duckdb_extensions()" in loaded_queries[0]
    assert not any("LOAD " in q for q in loaded_queries)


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

    (proj_dir / "project.yaml").write_text(
        yaml.safe_dump({**edited, "name": "Ignored Second Edit"}, sort_keys=False), encoding="utf-8"
    )
    with ProjectStore.open_project(proj_dir) as s4:
        assert s4.read_config()["name"] == "Disk Edited Name"

    legacy_new = tmp_path / "legacy_yaml_only"
    legacy_new.mkdir()
    (legacy_new / "project.yaml").write_text(
        yaml.safe_dump({"name": "Legacy Migrated", "link_mode": "link_only"}, sort_keys=False), encoding="utf-8"
    )
    with ProjectStore.open_project(legacy_new) as s_leg:
        assert s_leg.read_config()["name"] == "Legacy Migrated"
        assert s_leg.read_config()["link_mode"] == "link_only"
        assert "calibration" in s_leg.read_config()

    locked_dir = tmp_path / "locked_before_init"
    locked_dir.mkdir()
    ext_lock = portalocker.Lock(
        str(locked_dir / ".fuse.lock"), mode="a+", flags=portalocker.LOCK_EX | portalocker.LOCK_NB
    )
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
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'u1')"
        )
        con.execute(
            "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('u1', 'u2', 1.0)"
        )

        store_mod.hydrate_views(store)

        remaining = {
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema='main' AND table_name IN ('clusters', 'scored_pairs')"
            ).fetchall()
        }
        assert remaining == set()


def test_inmemory_write_parquet_atomic_overwrites_view_including_self_referential() -> None:
    """Verify write_parquet_atomic overwrites an existing DuckDB VIEW (including self-referential query) in an in-memory ProjectStore."""
    with ProjectStore.open_project(":memory:", project_name="InMem View", hydrate=False) as store:
        con = store.get_duckdb_connection()
        con.execute("CREATE VIEW tgt_view AS SELECT 1 AS id, 10 AS val UNION ALL SELECT 2 AS id, 20 AS val")

        rows = store.write_parquet_atomic(
            "SELECT id, val + 5 AS val FROM tgt_view", "ignored.parquet", mount_view_as="tgt_view"
        )
        assert rows == 2
        assert store.get_table_count("tgt_view") == 2
        assert con.execute("SELECT id, val FROM tgt_view ORDER BY id").fetchall() == [(1, 15), (2, 25)]
        rel_type = con.execute(
            "SELECT table_type FROM information_schema.tables WHERE table_schema='main' AND table_name='tgt_view'"
        ).fetchone()
        assert rel_type == ("BASE TABLE",)
        leftover_tmps = con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE temporary AND table_name LIKE '__fuse_tmp_%'"
        ).fetchall()
        assert leftover_tmps == []


def test_hydrate_views_preserves_active_tmp_parquet_and_phonetic_udfs_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        flags = dict(
            raw_con.execute(
                "SELECT name, value FROM duckdb_settings() WHERE name IN ('autoinstall_known_extensions', 'autoload_known_extensions')"
            ).fetchall()
        )
        assert flags == {"autoinstall_known_extensions": "false", "autoload_known_extensions": "false"}
        assert not any("LOAD splink_udfs" in s for s in executed)
        assert find_calls == 1
    finally:
        raw_con.close()

    monkeypatch.undo()
    bundled_con = duckdb.connect(":memory:")
    try:
        store_mod.register_phonetic_udfs(bundled_con)
        if store_mod._find_bundled_extension_dir() is not None:
            assert bundled_con.execute("SELECT double_metaphone('Smith'), soundex('Smith')").fetchone() == (
                ["SM0", "XMT"],
                "S530",
            )
    finally:
        bundled_con.close()


@pytest.mark.parametrize(("disk_ver", "active_ver"), [("v0001", "v1"), ("v1", "v0001")])
def test_hydrate_views_matches_padded_and_unpadded_model_versions(
    disk_ver: str, active_ver: str, tmp_path: Path
) -> None:
    """Verify _hydrate_cache and _hydrate_pairs resolve v1 <-> v0001 version padding in both directions on reopen."""
    proj_dir = tmp_path / f"pad_{disk_ver}_{active_ver}"
    with ProjectStore.open_project(proj_dir) as s1:
        cpq = s1.cache_dir / f"clusters_{disk_ver}.parquet"
        assert (
            s1.write_parquet_atomic(
                "SELECT 'c1' AS cluster_id, '1' AS unique_id", cpq, mount_view_as=f"clusters_{disk_ver}"
            )
            == 1
        )
        assert f"clusters_{disk_ver}" in s1.hydrated_views
        sdir = s1.pairs_dir / "h1" / "scored" / disk_ver
        sdir.mkdir(parents=True)
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2], "match_weight": [4.5]}), sdir / "part.parquet")
        s1.write_config({**s1.read_config(), "active_model_version": active_ver, "active_blocking_hash": "h1"})

    with ProjectStore.open_project(proj_dir) as s2:
        con = s2.get_duckdb_connection()
        assert con.execute("SELECT cluster_id, unique_id FROM clusters").fetchone() == ("c1", "1")
        assert con.execute("SELECT match_weight FROM scored_pairs").fetchone() == (4.5,)


def test_hydrate_views_edge_cases_and_missing_active_model_drops(tmp_path: Path) -> None:
    """Verify in-memory/lazy hydration, src_ prefix & __row preservation, unversioned clusters, non-digit pair dirs, and missing active version drops."""
    with ProjectStore.open_project(":memory:", hydrate=False) as mem_st:
        assert mem_st.hydrate_views() == []
        assert mem_st.write_parquet_atomic("SELECT 1 AS a", "ignored.parquet") == 0

    proj_dir = tmp_path / "hydrate_edges"
    with ProjectStore.open_project(proj_dir, hydrate=False) as s1:
        pq.write_table(pa.table({"__row": [99], "id": ["a"]}), s1.sources_dir / "src_crm.parquet")
        pq.write_table(pa.table({"cluster_id": ["c0"], "unique_id": ["a"]}), s1.cache_dir / "clusters.parquet")
        pq.write_table(pa.table({"col": ["fn"], "cnt": [1]}), s1.cache_dir / "profile_crm.parquet")
        pdir = s1.pairs_dir / "scored" / "v_custom"
        pdir.mkdir(parents=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [3.0]}), pdir / "p1.parquet"
        )
        pq.write_table(
            pa.table({"unique_id_l": ["3"], "unique_id_r": ["4"], "match_weight": [4.0], "extra": ["x"]}),
            pdir / "p2.parquet",
        )

        assert s1.write_parquet_atomic("SELECT 7 AS v", "cache/unmounted_rel.parquet") == 1
        assert s1.get_table_count("unmounted_rel") is None
        mounted = s1.hydrate_views()
        assert {"src_crm", "clusters", "profile_crm", "scored_v_custom", "scored_pairs"} <= set(mounted)
        con = s1.get_duckdb_connection()
        assert con.execute("SELECT __row, id FROM src_crm").fetchone() == (99, "a")
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (2,)

        pq.write_table(pa.table({"cluster_id": ["c1"], "unique_id": ["a"]}), s1.cache_dir / "clusters_v1.parquet")
        v1_dir = s1.pairs_dir / "scored" / "v1"
        v1_dir.mkdir(parents=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}), v1_dir / "part.parquet"
        )
        s1.write_config({**s1.read_config(), "active_model_version": "v99"})
        s1.hydrate_views(con)
        missing = {
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema='main' AND table_name IN ('clusters', 'scored_pairs')"
            ).fetchall()
        }
        assert missing == set()


def test_clean_orphan_spills_and_alt_temp_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify spill/corrupt-parquet cleanup, iterdir OSError resilience, alternate temp dir hashing, and phonetic UDF fallback."""
    with ProjectStore.open_project(":memory:", hydrate=False) as mem_st:
        mem_st.clean_orphan_spills()
        mem_st.apply_governor_limits()
        con = mem_st.get_duckdb_connection()
        assert con.execute("SELECT current_setting('preserve_insertion_order')").fetchone() == (False,)

    proj_dir = tmp_path / "spill_proj"
    with ProjectStore.open_project(proj_dir, hydrate=False) as st:
        st.apply_governor_limits()
        (st.temp_dir / "spill.tmp").write_bytes(b"junk")
        (st.temp_dir / "nested_spill").mkdir()
        (st.temp_dir / "nested_spill" / "inner.tmp").write_bytes(b"junk")
        fb_dir = Path(tempfile.gettempdir()) / "fused_temp" / store_mod.hash16(str(st.project_dir.resolve()))
        fb_dir.mkdir(parents=True, exist_ok=True)
        (fb_dir / "fb.tmp").write_bytes(b"fb")
        corrupt = st.cache_dir / "bad.part.parquet"
        corrupt.write_bytes(b"not_parquet")
        valid_src = st.sources_dir / "good.parquet"
        pq.write_table(pa.table({"id": [1]}), valid_src)
        (st.project_dir / "root_corrupt.tmp.parquet").write_bytes(b"bad_root")
        (st.project_dir / "review").mkdir(exist_ok=True)
        (st.project_dir / "review" / "bad_rev.tmp_deadbeef.parquet").write_bytes(b"bad_rev")

        st.clean_orphan_spills()
        assert not (st.temp_dir / "spill.tmp").exists()
        assert not (st.temp_dir / "nested_spill").exists()
        assert not (fb_dir / "fb.tmp").exists()
        assert not corrupt.exists()
        assert not (st.project_dir / "root_corrupt.tmp.parquet").exists()
        assert not (st.project_dir / "review" / "bad_rev.tmp_deadbeef.parquet").exists()
        assert valid_src.is_file()

        orig_iterdir = Path.iterdir
        monkeypatch.setattr(
            Path,
            "iterdir",
            lambda self_p: (_ for _ in ()).throw(OSError("perm")) if self_p == st.temp_dir else orig_iterdir(self_p),
        )
        st.clean_orphan_spills()
        monkeypatch.undo()

        alt_tmp = tmp_path / "alt_spill_root"
        monkeypatch.setattr(st.governor, "resolve_temp_directory", lambda *_a, **_kw: (alt_tmp, 4 * 1024**3))
        con = st.get_duckdb_connection()
        cur_tmp = con.execute("SELECT current_setting('temp_directory')").fetchone()
        assert cur_tmp is not None
        assert Path(str(cur_tmp[0])).resolve() == (alt_tmp / store_mod.hash16(str(st.project_dir.resolve()))).resolve()


def test_bundled_extension_resources_dir_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify load_bundled_extensions resolves versioned windows_amd64 extensions via resolve_resources_dir without FUSED_APPDIR."""
    monkeypatch.delenv("FUSED_APPDIR", raising=False)
    monkeypatch.setattr(duckdb_rt, "duckdb_platform_dir", lambda: "windows_amd64")
    monkeypatch.setattr(store_mod, "duckdb_platform_dir", lambda: "windows_amd64")
    res_root = tmp_path / "fake_res"
    ext_dir = res_root / "duckdb_extensions" / f"v{duckdb.__version__}" / store_mod.duckdb_platform_dir()
    ext_dir.mkdir(parents=True)
    (ext_dir / "splink_udfs.duckdb_extension").write_bytes(b"corrupt")
    monkeypatch.setattr(duckdb_rt, "resolve_resources_dir", lambda: res_root)
    raw_con = duckdb.connect(":memory:")
    try:
        with pytest.raises(FuseProblemError) as exc_info:
            store_mod.load_bundled_extensions(raw_con)
        assert exc_info.value.code == "DUCKDB_EXTENSION_CHECKSUM_MISMATCH"
    finally:
        raw_con.close()


def test_invalidate_normalization_artifacts_with_and_without_duckdb(tmp_path: Path) -> None:
    """Verify invalidate_normalization_artifacts cleans Parquet, DuckDB norm_/tf_ relations, counts, hydrated_views, and marks downstream stale."""
    disk_dir = tmp_path / "norm_inv"
    with ProjectStore.open_project(disk_dir) as st:
        st.write_config({**st.read_config(), "sources": [{"name": "cust"}]})
        st.mark_stage_done("ingest")
        st.mark_stage_done("normalize")
        st.mark_stage_done("blocking")
        norm_pq = st.cache_dir / "norm_cust.parquet"
        tf_pq = st.cache_dir / "tf_fn.parquet"
        st.write_parquet_atomic("SELECT 1 AS id", norm_pq, mount_view_as="norm_cust")
        st.write_parquet_atomic("SELECT 'ada' AS fn, 1.0 AS tf_fn", tf_pq, mount_view_as="tf_fn")
        assert "norm_cust" in st.hydrated_views
        assert st.get_table_count("norm_cust") == 1

        state = st.invalidate_normalization_artifacts(reason="Macro edited")
        assert not norm_pq.exists()
        assert not tf_pq.exists()
        assert "norm_cust" not in st.hydrated_views
        assert st.get_table_count("norm_cust") is None
        assert (state["normalize"]["status"], state["blocking"]["status"]) == ("stale", "stale")
        assert state["blocking"]["stale_reason"] == "Macro edited"
        rem = (
            st.get_duckdb_connection()
            .execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema='main' AND (starts_with(table_name, 'norm_') OR starts_with(table_name, 'tf_'))"
            )
            .fetchall()
        )
        assert rem == []

    with ProjectStore.open_project(disk_dir, hydrate=False) as cold_st:
        cold_st.mark_stage_done("normalize")
        pq.write_table(pa.table({"id": [1]}), cold_st.cache_dir / "norm_cust.parquet")
        pq.write_table(pa.table({"val": ["a"]}), cold_st.cache_dir / "tf_fn.parquet")
        cold_state = cold_st.invalidate_normalization_artifacts()
        assert not (cold_st.cache_dir / "norm_cust.parquet").exists()
        assert not (cold_st.cache_dir / "tf_fn.parquet").exists()
        assert cold_state["normalize"]["stale_reason"] == store_mod.DEFAULT_STALE_REASONS["normalize"]

    with ProjectStore.open_project(":memory:", hydrate=False) as mem_st:
        mem_st.mark_stage_done("ingest")
        mem_st.mark_stage_done("normalize")
        mem_st.write_parquet_atomic("SELECT 1 AS id", "ignored.parquet", mount_view_as="norm_mem")
        mem_state = mem_st.invalidate_normalization_artifacts()
        assert mem_st.get_table_count("norm_mem") is None
        assert mem_state["normalize"]["status"] == "stale"


def test_hydration_version_sorting_unversioned_fallback(tmp_path: Path) -> None:
    """Verify _ver_key numeric ordering (v2 < v10), unversioned fallback under active_model_version, and non-dir pairs skip."""
    ver_dir = tmp_path / "ver_sort"
    with ProjectStore.open_project(ver_dir) as st:
        pq.write_table(pa.table({"x": [1]}), st.cache_dir / "a_cache.parquet")
        pq.write_table(pa.table({"cluster_id": ["c2"], "unique_id": ["u2"]}), st.cache_dir / "clusters_v2.parquet")
        pq.write_table(pa.table({"cluster_id": ["c10"], "unique_id": ["u10"]}), st.cache_dir / "clusters_v10.parquet")
        mounted = st.hydrate_views()
        assert {"a_cache", "clusters_v2", "clusters_v10", "clusters"} <= set(mounted)
        assert st.get_duckdb_connection().execute("SELECT cluster_id FROM clusters").fetchone() == ("c10",)

    fb_dir = tmp_path / "unver_fb"
    with ProjectStore.open_project(fb_dir, hydrate=False) as st2:
        pq.write_table(pa.table({"cluster_id": ["c_base"], "unique_id": ["u0"]}), st2.cache_dir / "clusters.parquet")
        (st2.pairs_dir / "readme.txt").write_text("ignore me", encoding="utf-8")
        pdir = st2.pairs_dir / "zzzz" / "scored" / "v_custom"
        pdir.mkdir(parents=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [2.5]}), pdir / "part.parquet"
        )
        st2.write_config({**st2.read_config(), "active_model_version": "v99"})
        con2 = st2.get_duckdb_connection()
        assert con2.execute("SELECT cluster_id FROM clusters").fetchone() == ("c_base",)
        assert con2.execute("SELECT match_weight FROM scored_pairs").fetchone() == (2.5,)


def test_direct_duckdb_spill_cleanup_and_lex_alt_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify get_duckdb_connection cleans spills directly and hashes alt temp dir > temp_dir."""
    raw_dir = tmp_path / "direct_spill"
    raw_dir.mkdir()
    raw_st = ProjectStore(raw_dir)
    (raw_st.temp_dir).mkdir(parents=True, exist_ok=True)
    (raw_st.temp_dir / "leftover.tmp").write_bytes(b"stale")
    alt_zzz = tmp_path / "zzz_alt_spill"
    monkeypatch.setattr(raw_st.governor, "resolve_temp_directory", lambda *_a, **_kw: (alt_zzz, 4 * 1024**3))
    try:
        con = raw_st.get_duckdb_connection()
        assert not (raw_st.temp_dir / "leftover.tmp").exists()
        cur_tmp = con.execute("SELECT current_setting('temp_directory')").fetchone()
        assert cur_tmp is not None
        assert (
            Path(str(cur_tmp[0])).resolve() == (alt_zzz / store_mod.hash16(str(raw_st.project_dir.resolve()))).resolve()
        )
    finally:
        raw_st.close()


def test_parents4_extensions_and_external_con_hydration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify empty ext dir error, parents[4]/resources discovery, pre-connect hydrate_views(con), and adhoc norm_ drop."""
    empty_app = tmp_path / "empty_app"
    empty_ext = (
        empty_app / "resources" / "duckdb_extensions" / f"v{duckdb.__version__}" / store_mod.duckdb_platform_dir()
    )
    empty_ext.mkdir(parents=True)
    monkeypatch.setenv("FUSED_APPDIR", str(empty_app))
    mc = duckdb.connect(":memory:")
    try:
        with pytest.raises(FuseProblemError) as miss_exc:
            store_mod.load_bundled_extensions(mc)
        assert (miss_exc.value.status_code, miss_exc.value.code) == (500, "DUCKDB_EXTENSION_MISSING")

        monkeypatch.delenv("FUSED_APPDIR", raising=False)
        monkeypatch.setattr(duckdb_rt, "resolve_resources_dir", lambda: tmp_path / "nonexistent_res")
        store_mod.load_bundled_extensions(mc)
        if store_mod._find_bundled_extension_dir() is not None:
            assert mc.execute("SELECT double_metaphone('Smith')").fetchone() == (["SM0", "XMT"],)
    finally:
        mc.close()

    pre_hyd = ProjectStore.open_project(tmp_path / "adhoc_norm", hydrate=False)
    try:
        pq.write_table(pa.table({"id": [1]}), pre_hyd.sources_dir / "items.parquet")
        ext_con = duckdb.connect(":memory:")
        try:
            mounted = pre_hyd.hydrate_views(ext_con)
            assert "src_items" in mounted
            assert ext_con.execute("SELECT id FROM src_items").fetchone() == (1,)
        finally:
            ext_con.close()
        con = pre_hyd.get_duckdb_connection()
        con.execute("CREATE TABLE norm_adhoc AS SELECT 1 AS id")
        pre_hyd.invalidate_normalization_artifacts()
        assert (
            con.execute("SELECT table_name FROM information_schema.tables WHERE table_name='norm_adhoc'").fetchall()
            == []
        )
    finally:
        pre_hyd.close()


def test_hydrate_sources_uses_file_row_number_and_falls_back_when_column_exists(tmp_path: Path) -> None:
    """Verify _hydrate_sources mounts file_row_number + 1 AS __row with explicit cols and falls back only when file_row_number exists."""
    proj_dir = tmp_path / "frn_hydrate"
    with ProjectStore.open_project(proj_dir, hydrate=False) as st:
        pq.write_table(pa.table({"raw_id": ["u1", "u2"], "fn": ["Ada", "Bob"]}), st.sources_dir / "plain.parquet")
        pq.write_table(pa.table({"id": [10, 20], "fn": ["G", "H"]}), st.sources_dir / "unmapped.parquet")
        pq.write_table(
            pa.table({"file_row_number": [70, 80], "fn": ["Cat", "Dan"]}), st.sources_dir / "has_frn.parquet"
        )
        pq.write_table(
            pa.table({"File_Row_Number": [90, 95], "fn": ["Eve", "Fay"]}), st.sources_dir / "has_frn_ci.parquet"
        )
        st.write_config({**st.read_config(), "sources": [{"name": "plain", "mapping": {"raw_id": "unique_id"}}]})

        con = st.get_duckdb_connection()
        mounted = st.hydrate_views(con)
        assert {"src_plain", "src_unmapped", "src_has_frn", "src_has_frn_ci"} <= set(mounted)

        vdefs = dict(
            con.execute(
                "SELECT view_name, sql FROM duckdb_views() WHERE view_name IN ('src_plain', 'src_unmapped', 'src_has_frn', 'src_has_frn_ci')"
            ).fetchall()
        )
        for vname in ("src_plain", "src_unmapped"):
            assert "(file_row_number + 1) AS __row" in vdefs[vname]
            assert "file_row_number =" in vdefs[vname]
            assert "row_number() OVER ()" not in vdefs[vname]
            assert ", * FROM" not in vdefs[vname]

        plain_desc = con.execute("DESCRIBE src_plain").fetchall()
        assert [(r[0], r[1]) for r in plain_desc] == [("__row", "BIGINT"), ("unique_id", "VARCHAR"), ("fn", "VARCHAR")]
        assert con.execute("SELECT __row, unique_id, fn FROM src_plain ORDER BY __row").fetchall() == [
            (1, "u1", "Ada"),
            (2, "u2", "Bob"),
        ]
        unmapped_desc = con.execute("DESCRIBE src_unmapped").fetchall()
        assert [(r[0], r[1]) for r in unmapped_desc] == [("__row", "BIGINT"), ("id", "BIGINT"), ("fn", "VARCHAR")]
        assert con.execute("SELECT __row, id, fn FROM src_unmapped ORDER BY __row").fetchall() == [
            (1, 10, "G"),
            (2, 20, "H"),
        ]

        for vname, expected_vals in (
            ("src_has_frn", [(1, 70, "Cat"), (2, 80, "Dan")]),
            ("src_has_frn_ci", [(1, 90, "Eve"), (2, 95, "Fay")]),
        ):
            assert "row_number() OVER (ORDER BY " in vdefs[vname]
            assert ") AS __row" in vdefs[vname]
            assert "file_row_number=true" not in vdefs[vname]
            assert con.execute(f"SELECT * FROM {vname} ORDER BY __row").fetchall() == expected_vals


def test_hydrate_sources_applies_mapping_in_fallback_branch(tmp_path: Path) -> None:
    """Verify _hydrate_sources preserves column mapping when falling back from file_row_number=true."""
    proj_dir = tmp_path / "frn_mapped_fallback"
    with ProjectStore.open_project(proj_dir, hydrate=False) as st:
        pq.write_table(
            pa.table({"file_row_number": [70, 80], "raw_id": ["m1", "m2"]}), st.sources_dir / "mapped_frn.parquet"
        )
        st.write_config({**st.read_config(), "sources": [{"name": "mapped_frn", "mapping": {"raw_id": "unique_id"}}]})
        con = st.get_duckdb_connection()
        st.hydrate_views(con)
        desc = [(r[0], r[1]) for r in con.execute("DESCRIBE src_mapped_frn").fetchall()]
        assert desc == [("__row", "BIGINT"), ("file_row_number", "BIGINT"), ("unique_id", "VARCHAR")]
        assert con.execute(
            "SELECT __row, file_row_number, unique_id FROM src_mapped_frn ORDER BY __row"
        ).fetchall() == [(1, 70, "m1"), (2, 80, "m2")]


def test_hydrate_views_ignores_parquet_dirs_logs_corrupt_files_and_lazy_udfs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify _valid_pqs skips .parquet directories (PA2-A2-01), hydrate_views logs corrupt artifacts & propagates closed con (PA1-A2-02), and store.py defers UDF imports (PA1-A2-06)."""
    import logging
    import subprocess
    import sys

    proj_dir = tmp_path / "dir_and_corrupt_hydrate"
    with ProjectStore.open_project(proj_dir, hydrate=False) as st:
        # Directory ending with .parquet must be ignored cleanly
        (st.sources_dir / "partitioned.parquet").mkdir(parents=True)
        (st.cache_dir / "dir_cache.parquet").mkdir(parents=True)

        # Healthy source + corrupt source/cache/scored Parquets
        pq.write_table(pa.table({"id": [1], "name": ["Ada"]}), st.sources_dir / "healthy.parquet")
        bad_src = st.sources_dir / "broken_src.parquet"
        bad_cache = st.cache_dir / "broken_cache.parquet"
        bad_pair_dir = st.pairs_dir / "h1" / "scored" / "v1"
        bad_pair_dir.mkdir(parents=True)
        bad_pair = bad_pair_dir / "broken_pair.parquet"
        bad_src.write_bytes(b"not_parquet")
        bad_cache.write_bytes(b"not_parquet")
        bad_pair.write_bytes(b"not_parquet")

        con = st.get_duckdb_connection()
        with caplog.at_level(logging.WARNING, logger="fused_engine.storage.store"):
            mounted = st.hydrate_views(con)

        assert "src_healthy" in mounted
        assert "src_partitioned" not in mounted
        assert "dir_cache" not in mounted
        assert "broken_src" not in mounted
        assert str(bad_src.resolve()) in caplog.text
        assert str(bad_cache.resolve()) in caplog.text
        assert str(bad_pair_dir) in caplog.text

        closed_con = duckdb.connect(":memory:")
        closed_con.close()
        with pytest.raises(duckdb.ConnectionException):
            st.hydrate_views(closed_con)

    probe = "import sys, fused_engine.storage.store; print(int('phonenumbers' in sys.modules), int('doublemetaphone' in sys.modules))"
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "0 0"


def test_f083_blocking_hash_change_drops_and_blocks_stale_scored_and_pool(tmp_path: Path) -> None:
    """Verify F-083: changing active_blocking_hash drops live stale views and never mounts/serves older hash artifacts."""
    from fused_engine.storage.store import find_pool_parquets, find_scored_parquets, find_scored_source_for_con

    proj_dir = tmp_path / "f083_bhash"
    with ProjectStore.open_project(proj_dir, project_name="HashScope") as st:
        old_scored = st.pairs_dir / "hash_old" / "scored" / "v0001"
        old_pool = st.pairs_dir / "hash_old" / "pool"
        old_scored.mkdir(parents=True)
        old_pool.mkdir(parents=True)
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [4.0]}), old_scored / "part_0.parquet"
        )
        pq.write_table(
            pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [4.0]}),
            old_pool / "review_pool_v0001.parquet",
        )

        st.write_config({**st.read_config(), "active_blocking_hash": "hash_old", "active_model_version": "v0001"})
        con = st.get_duckdb_connection()
        st.hydrate_views(con)
        assert "scored_pairs" in st.hydrated_views
        assert len(find_scored_parquets(st, "v0001")) == 1
        assert len(find_pool_parquets(st, "v0001")) == 1

        st.write_config({**st.read_config(), "active_blocking_hash": "hash_new"})
        assert "scored_pairs" not in st.hydrated_views
        assert find_scored_parquets(st, "v0001") == []
        assert find_pool_parquets(st, "v0001") == []
        assert find_scored_source_for_con(con, st, "v0001", fallback_any=True, include_pool=True) is None
        views = {
            str(r[0]) for r in con.execute("SELECT view_name FROM duckdb_views() WHERE schema_name = 'main'").fetchall()
        }
        assert "scored_pairs" not in views
        assert "scored_v0001" not in views

    with ProjectStore.open_project(proj_dir, hydrate=True) as reopened:
        assert "scored_pairs" not in reopened.hydrated_views
        assert find_scored_parquets(reopened) == []
        assert find_pool_parquets(reopened) == []


def test_f102_clean_orphan_spills_preserves_resumable_train_checkpoints_and_validates_json(tmp_path: Path) -> None:
    """Verify F-102: clean_orphan_spills keeps active/interrupted train_ckpt/retrain_ckpt JSON while sweeping done leftovers and spills."""
    import threading

    from fused_engine.jobs.context import JobContext
    from fused_engine.jobs.manager import boot_recover
    from fused_engine.storage.models import Job

    proj_dir = tmp_path / "f102_ckpts"
    with ProjectStore.open_project(proj_dir, project_name="TrainResume") as st:
        with st.uow() as s:
            s.add_all(
                [
                    Job(id="j_train_run", kind="train_em", status="running"),
                    Job(id="j_retrain_int", kind="retrain_round", status="interrupted"),
                    Job(id="j_train_done", kind="train_em", status="done"),
                ]
            )
        t_keep = st.temp_dir / "train_ckpt_j_train_run.json"
        r_keep = st.temp_dir / "retrain_ckpt_j_retrain_int.json"
        d_sweep = st.temp_dir / "train_ckpt_j_train_done.json"
        spill = st.temp_dir / "duckdb_temp_spill.tmp"
        t_keep.write_text('{"stage": "em_done"}', encoding="utf-8")
        r_keep.write_text('{"stage": "m_updated"}', encoding="utf-8")
        d_sweep.write_text('{"stage": "done"}', encoding="utf-8")
        spill.write_bytes(b"orphan")

        ctx = JobContext(job_id="j_train_run", kind="train_em", params={}, store=st, cancel_flag=threading.Event())
        ctx.record_checkpoint("estimate_u", "0", str(t_keep), row_count=10, duration_ms=5)
        assert ctx.is_checkpoint_done("estimate_u", "0") is True

    with ProjectStore.open_project(proj_dir, hydrate=False) as reopened:
        boot_recover(reopened)
        assert (reopened.temp_dir / "train_ckpt_j_train_run.json").is_file()
        assert (reopened.temp_dir / "retrain_ckpt_j_retrain_int.json").is_file()
        assert not (reopened.temp_dir / "train_ckpt_j_train_done.json").exists()
        assert not (reopened.temp_dir / "duckdb_temp_spill.tmp").exists()

        ctx2 = JobContext(
            job_id="j_train_run", kind="train_em", params={}, store=reopened, cancel_flag=threading.Event()
        )
        assert ctx2.is_checkpoint_done("estimate_u", "0") is True
        (reopened.temp_dir / "train_ckpt_j_train_run.json").write_text("{corrupt", encoding="utf-8")
        assert ctx2.is_checkpoint_done("estimate_u", "0") is False


def test_is_env_extension_dir_empty_dir_skip_hash_oserror_and_orphan_nonrecursive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify is_env_extension_dir isolation, empty extension dir skipping, hash OSError, and non-recursive root orphan sweep."""
    ver, plat = duckdb.__version__, duckdb_rt.duckdb_platform_dir()
    env_root = tmp_path / "m_env_ext"
    ver_plat = env_root / f"v{ver}" / plat
    ver_plat.mkdir(parents=True)
    (ver_plat / "excel.duckdb_extension").write_bytes(b"stub")

    monkeypatch.setenv("FUSE_DUCKDB_EXTENSIONS_DIR", str(env_root))
    monkeypatch.delenv("FUSED_APPDIR", raising=False)
    assert duckdb_rt.is_env_extension_dir(Path(str(ver_plat)), ver, plat) is True
    assert duckdb_rt.is_env_extension_dir(Path(str(env_root)), ver, plat) is True
    assert duckdb_rt.is_env_extension_dir(tmp_path / "aaa_before", ver, plat) is False
    assert duckdb_rt.is_env_extension_dir(tmp_path / "zzz_after", ver, plat) is False

    monkeypatch.setenv("FUSED_APPDIR", str(tmp_path / "app_root"))
    assert duckdb_rt.is_env_extension_dir(ver_plat, ver, plat) is False
    monkeypatch.delenv("FUSED_APPDIR", raising=False)

    # An existing but empty resources extension dir must NOT match _has_duckdb_ext; fallback continues to env dir.
    empty_res = tmp_path / "empty_res_dir"
    (empty_res / "duckdb_extensions" / f"v{ver}" / plat).mkdir(parents=True)
    monkeypatch.setattr(duckdb_rt, "__file__", str(tmp_path / "a" / "b" / "c" / "d" / "duckdb_runtime.py"))
    monkeypatch.setattr(duckdb_rt, "resolve_resources_dir", lambda: empty_res)
    assert store_mod._find_bundled_extension_dir() == ver_plat

    # Missing pinned file raises DUCKDB_EXTENSION_CHECKSUM_MISMATCH via OSError handler.
    missing_pinned = tmp_path / "splink_udfs.duckdb_extension"
    with pytest.raises(FuseProblemError) as os_exc:
        duckdb_rt.verify_bundled_extension_sha256(
            missing_pinned, ver="1.5.6", plat_dir="windows_amd64", app_dir=None, from_env=False
        )
    assert os_exc.value.code == "DUCKDB_EXTENSION_CHECKSUM_MISMATCH"
    assert "Failed to hash" in os_exc.value.detail

    # clean_orphan_spills sweeps root dotfiles (< '.fuse.lock') while NOT recursing into non-artifact dirs like libraries/.
    proj_dir = tmp_path / "orphan_scope"
    with ProjectStore.open_project(proj_dir, hydrate=False) as st:
        dot_tmp = st.project_dir / ".a.tmp"
        dot_tmp.write_bytes(b"dot_orphan")
        lib_tmp = st.project_dir / "libraries" / "keep.tmp"
        lib_tmp.parent.mkdir(parents=True, exist_ok=True)
        lib_tmp.write_bytes(b"keep_in_libraries")

    with ProjectStore.open_project(proj_dir, hydrate=False) as reopened:
        assert not (reopened.project_dir / ".a.tmp").exists()
        assert (reopened.project_dir / "libraries" / "keep.tmp").is_file()


def test_pair_discovery_version_keys_bases_and_fallbacks(tmp_path: Path) -> None:
    """Verify pair_discovery version keys, base scans, and empty-store guards."""
    assert pair_disc._ver_key(Path("v12.parquet")) == (1, 12, "v12")
    assert pair_disc._ver_key(Path("foo_v1_v2.parquet")) == (1, 2, "foo_v1_v2")
    assert pair_disc.scored_version_tags("1") == ["v1", "v0001"]
    assert pair_disc.scored_version_tags("v1") == ["v1", "v0001"]

    pq_dir = tmp_path / "valid_pqs"
    pq_dir.mkdir()
    ok_pq = pq_dir / "ok.parquet"
    pq.write_table(pa.table({"a": [1]}), ok_pq)
    (pq_dir / "bad.part.parquet").write_bytes(b"corrupt")
    (pq_dir / "sub.parquet").mkdir()
    assert pair_disc._valid_pqs(pq_dir) == [ok_pq]

    no_attr_store = type("NoAttr", (), {})()
    assert pair_disc.find_scored_parquets(no_attr_store) == []
    assert pair_disc.find_pool_parquets(no_attr_store) == []
    with ProjectStore.open_project(":memory:") as mem:
        assert pair_disc.find_scored_parquets(mem) == []
        assert pair_disc.find_pool_parquets(mem) == []


def test_pair_discovery_scored_and_pool_resolution(tmp_path: Path) -> None:
    """Verify _scored_bases, _pool_bases, _latest_scored_dir_files, and fallback_any behavior."""
    with ProjectStore.open_project(tmp_path / "pd_proj", hydrate=False) as st:
        pdir = st.pairs_dir
        (pdir / "stray_file.txt").write_text("x", encoding="utf-8")
        for rel in (
            "scored/scored",
            "pool/pool",
            "scored/v1",
            "scored/v2",
            "scored/v3/sub",
            "h1/scored/v1",
            "h1/pool/v1",
            "pool/v2",
        ):
            (pdir / rel).mkdir(parents=True)

        assert set(pair_disc._scored_bases(pdir, None)) == {pdir / "scored", pdir / "h1" / "scored"}
        assert pair_disc._pool_bases(pdir, None) == [pdir / "pool", pdir / "h1" / "pool"]

        s_v1 = pdir / "scored" / "scored_v1.parquet"
        s_v2 = pdir / "scored" / "scored_v2.parquet"
        s_v3 = pdir / "scored" / "v3" / "sub" / "chunk.parquet"
        s_flat = pdir / "scored" / "flat.parquet"
        s_extra = pdir / "scored" / "v1_extra.parquet"
        p_v1 = pdir / "h1" / "pool" / "v1" / "custom.parquet"
        p_stem = pdir / "pool" / "pool_v1.parquet"
        p_v2 = pdir / "pool" / "v2" / "review_pool_v2.parquet"
        for f in (s_v1, s_v2, s_v3, s_flat, s_extra, p_v1, p_stem, p_v2):
            pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2]}), f)

        assert pair_disc._latest_scored_dir_files([(pdir / "scored", s_flat)]) == [s_flat]
        assert pair_disc._latest_scored_dir_files([(pdir / "scored", s_v1), (pdir / "scored", s_v2)]) == [s_v2]
        assert pair_disc.find_scored_parquets(st) == [s_v3]
        assert pair_disc.find_scored_parquets(st, "v99", fallback_any=False) == []
        assert pair_disc.find_scored_parquets(st, "v99") == [s_v3]
        assert pair_disc.find_scored_parquets(st, "v1") == [s_v1]
        assert pair_disc.find_pool_parquets(st) == [p_v2]
        assert pair_disc.find_pool_parquets(st, "v99", fallback_any=False) == []
        assert pair_disc.find_pool_parquets(st, "v99") == [p_v2]
        assert set(pair_disc.find_pool_parquets(st, "v1")) == {p_v1, p_stem}
        s_v1.unlink()
        assert pair_disc.find_scored_parquets(st, "v1", fallback_any=False) == []


def test_find_scored_source_for_con_views_tables_and_pools(tmp_path: Path) -> None:
    """Verify find_scored_source_for_con respects active_blocking_hash, view vs base table, and pool fallback."""
    with ProjectStore.open_project(":memory:") as mem:
        con = mem.get_duckdb_connection()
        con.execute("CREATE TABLE scored_v1 AS SELECT 1 AS unique_id_l, 2 AS unique_id_r")
        con.execute("CREATE TABLE scored_pairs AS SELECT 1 AS unique_id_l, 2 AS unique_id_r")
        con.execute("CREATE TABLE review_pool AS SELECT 1 AS unique_id_l, 2 AS unique_id_r")
        assert pair_disc.find_scored_source_for_con(con, mem, "v1") == '"scored_v1"'
        assert pair_disc.find_scored_source_for_con(con, mem, "v9", fallback_any=False) is None
        assert pair_disc.find_scored_source_for_con(con, mem, "v9", fallback_any=True) == '"scored_pairs"'
        con.execute("DROP TABLE scored_v1")
        con.execute("DROP TABLE scored_pairs")
        assert pair_disc.find_scored_source_for_con(con, mem, None, fallback_any=False, include_pool=True) is None
        assert (
            pair_disc.find_scored_source_for_con(con, mem, None, fallback_any=True, include_pool=True)
            == '"review_pool"'
        )

    with ProjectStore.open_project(tmp_path / "src_con_proj", hydrate=False) as st:
        con = st.get_duckdb_connection()
        con.execute("CREATE VIEW scored_v1 AS SELECT 1 AS unique_id_l, 2 AS unique_id_r")
        assert pair_disc.find_scored_source_for_con(con, st, "v1") == '"scored_v1"'
        st.write_config({**st.read_config(), "active_blocking_hash": "h_none"})
        assert pair_disc.find_scored_source_for_con(con, st, "v1") is None
        assert pair_disc._is_duckdb_view(con, "scored_v1") is False
        con.execute("CREATE TABLE scored_v1 AS SELECT 1 AS unique_id_l, 2 AS unique_id_r")
        assert pair_disc.find_scored_source_for_con(con, st, "v1") == '"scored_v1"'
        con.execute("DROP TABLE scored_v1")

        pool_dir = st.pairs_dir / "h_none" / "pool"
        pool_dir.mkdir(parents=True)
        pool_pq = pool_dir / "review_pool_v1.parquet"
        pq.write_table(pa.table({"unique_id_l": [1], "unique_id_r": [2]}), pool_pq)
        src_pool = pair_disc.find_scored_source_for_con(con, st, "v1", include_pool=True)
        assert src_pool is not None
        assert "review_pool_v1.parquet" in src_pool
        src_no_mv = pair_disc.find_scored_source_for_con(con, st, None, include_pool=True)
        assert src_no_mv is not None
        assert "review_pool_v1.parquet" in src_no_mv


def test_duckdb_runtime_platform_and_inmem_parquet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify duckdb_platform_dir edges, _protected_temp_paths guards, and in-memory write_parquet_atomic."""
    import platform
    import sys

    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    for plat, expected in (
        ("".join(["win", "32"]), "windows_amd64"),
        ("".join(["dar", "win"]), "osx_amd64"),
        ("zos", "linux_amd64"),
        ("aix", "linux_amd64"),
    ):
        monkeypatch.setattr(sys, "platform", plat)
        assert duckdb_rt.duckdb_platform_dir() == expected
    monkeypatch.undo()

    assert duckdb_rt._protected_temp_paths(type("NoMem", (), {})()) == set()
    assert duckdb_rt._protected_temp_paths(type("BadSql", (), {"in_memory": False, "sqlite_path": "bad"})()) == set()

    with ProjectStore.open_project(":memory:") as mem:
        mem.clean_orphan_spills()
        assert mem._spills_cleaned is True
        assert mem.write_parquet_atomic("SELECT 1 AS a", "ignored.parquet", mount_view_as=None) == 0
        assert mem.write_parquet_atomic("SELECT 1 AS a UNION ALL SELECT 2", "ignored.parquet", mount_view_as="m_t") == 2
        assert mem.get_table_count("m_t") == 2
        assert "m_t" in mem.hydrated_views


def test_duckdb_runtime_protected_paths_and_governor_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _protected_temp_paths, nested spill sweeps, and governor temp_dir OSError fallback."""
    from fused_engine.storage.models import Job, JobCheckpoint

    assert duckdb_rt._is_preserved_path(tmp_path, set()) is False
    with ProjectStore.open_project(tmp_path / "rt_proj", hydrate=False) as st:
        abs_keep = st.temp_dir / "nested" / "keep.parquet"
        abs_keep.parent.mkdir(parents=True, exist_ok=True)
        abs_keep.write_bytes(b"keep")
        drop_file = st.temp_dir / "nested" / "drop.tmp"
        drop_file.write_bytes(b"drop")
        drop_dir = st.temp_dir / "nested" / "empty_dir"
        drop_dir.mkdir()
        with st.uow() as s:
            s.add(Job(id="j_prot", kind="predict", status="running"))
            s.add(
                JobCheckpoint(
                    job_id="j_prot",
                    step="s1",
                    chunk_key="0",
                    status="done",
                    output_path=":memory:",
                    row_count=1,
                    duration_ms=1,
                )
            )
            s.add(
                JobCheckpoint(
                    job_id="j_prot",
                    step="s2",
                    chunk_key="1",
                    status="done",
                    output_path=str(abs_keep),
                    row_count=1,
                    duration_ms=1,
                )
            )

        protected = duckdb_rt._protected_temp_paths(st)
        assert abs_keep.resolve() in protected
        assert all(p.name != ":memory:" for p in protected)
        assert (st.temp_dir / "train_ckpt_j_prot.json").resolve() in protected
        assert duckdb_rt._sweep_spill_dir(st.temp_dir, preserve=protected) is True
        assert abs_keep.is_file()
        assert not drop_file.exists()
        assert not drop_dir.exists()

        fb_root = tmp_path / "alt_fb"
        fb_hashed = fb_root / duckdb_rt.hash16(str(st.project_dir.resolve()))
        monkeypatch.setattr(st.governor, "resolve_temp_directory", lambda _d, _b: (fb_root, 4 * 1024**3))
        con = st.get_duckdb_connection()
        assert fb_hashed.is_dir()

        orig_mkdir = Path.mkdir

        def _deny_fb_mkdir(self_p: Path, *a: Any, **kw: Any) -> None:
            if self_p == fb_hashed:
                raise OSError("denied")
            orig_mkdir(self_p, *a, **kw)

        monkeypatch.setattr(Path, "mkdir", _deny_fb_mkdir)
        monkeypatch.setattr(st.governor, "get_disk_free_bytes", lambda _p: 4 * 1024**3)
        duckdb_rt.apply_governor_limits(st, con=con, estimated_spill_bytes=1)
        max_sz = con.execute("SELECT current_setting('max_temp_directory_size')").fetchone()
        assert max_sz is not None
        assert "2.0" in str(max_sz[0])


def test_view_hydration_bind_ver_clusters_stale_drop_and_config_fallback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify view_hydration _bind_ver, unversioned clusters.parquet, stale view drop, and config error fallback."""
    bound: dict[str, str] = {}
    view_hyd._bind_ver(bound, "clusters_", "abc", "SELECT 1")
    assert bound == {}
    view_hyd._bind_ver(bound, "clusters_", "02", "SELECT 2")
    assert bound == {"clusters_v2": "SELECT 2", "clusters_v0002": "SELECT 2"}

    no_db_store = ProjectStore(tmp_path / "no_db_yet")
    assert view_hyd._read_hydration_config(no_db_store) == {}
    no_db_store._config_cache = {"name": "CachedOnly"}
    assert view_hyd._read_hydration_config(no_db_store) == {"name": "CachedOnly"}

    class _BadCfgStore:
        def __init__(self) -> None:
            self._config_cache = {"x": 1}
            self.in_memory = False
            self.sqlite_path = tmp_path / "missing.sqlite"

        def read_config(self) -> dict[str, Any]:
            raise RuntimeError("cfg_boom")

    with caplog.at_level("WARNING", logger="fused_engine.storage.view_hydration"):
        assert view_hyd._read_hydration_config(_BadCfgStore()) == {}
    assert "cfg_boom" in caplog.text

    with ProjectStore.open_project(tmp_path / "vh_proj", hydrate=False) as st:
        pq.write_table(pa.table({"cluster_id": ["plain"]}), st.cache_dir / "clusters.parquet")
        pq.write_table(pa.table({"cluster_id": ["v1"]}), st.cache_dir / "clusters_v1.parquet")
        con = st.get_duckdb_connection()
        con.execute("CREATE VIEW scored_v9 AS SELECT 1 AS a")
        mounted = st.hydrate_views(con)
        assert "clusters" in mounted
        assert "clusters_v1" in mounted
        assert con.execute("SELECT cluster_id FROM clusters").fetchone() == ("plain",)
        assert pair_disc._is_duckdb_view(con, "scored_v9") is False
        assert view_hyd._try_mount_view(con, "bad_v", "SELECT * FROM does_not_exist", tmp_path, []) is False
