"""Integration tests for .fuse 1.0.0 storage freeze and golden v0.3/v0.4 migrations (PR 0.6-01)."""

from __future__ import annotations

import errno
import json
import logging
import shutil
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

import fused_engine.storage.database as sdb
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.context import JobContext
from fused_engine.predict.pool import read_pool_link_type
from fused_engine.schemas import ProjectConfigV1, upcast_project_config
from fused_engine.storage.manifest import CURRENT_FORMAT_VERSION, MANIFEST_FILENAME, POOL_META_KEY
from fused_engine.storage.models import BridgeResolution, ClusterTombstone, JobCheckpoint, Meta, ModelVersion
from fused_engine.storage.store import ProjectStore

FIXTURES_ROOT = Path(__file__).resolve().parent.parent / "fixtures"
V03_ROOT = FIXTURES_ROOT / "fuse_v0_3"
V04_ROOT = FIXTURES_ROOT / "fuse_v0_4"
ALL_STAGE_NAMES = frozenset(
    {
        "ingest",
        "normalize",
        "blocking",
        "comparisons",
        "training",
        "predict",
        "review",
        "dashboard",
        "outputs",
        "export",
    }
)


def _copy_fixture(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _assert_zero_link_type_sidecars(proj_dir: Path) -> None:
    assert list(proj_dir.rglob("*.link_type")) == []


def _assert_manifest_v1(proj_dir: Path) -> dict[str, Any]:
    mpath = proj_dir / MANIFEST_FILENAME
    assert mpath.is_file()
    data: dict[str, Any] = json.loads(mpath.read_text(encoding="utf-8"))
    assert data["format_version"] == CURRENT_FORMAT_VERSION == "1.0.0"
    assert data["schema_version"] == sdb.CURRENT_SCHEMA_VERSION == "1.3.0"
    return data


@pytest.mark.integration
def test_v03_single_dedupe_lossless_migration_and_pool_metadata(tmp_path: Path) -> None:
    """Verify lossless v0.3.0 single-source dedupe -> 1.0.0 migration, JSON upcasters, and zero .link_type sidecars."""
    proj = _copy_fixture(V03_ROOT / "single_dedupe", tmp_path / "v03_single_dedupe")
    assert not (proj / MANIFEST_FILENAME).exists()
    assert len(list(proj.rglob("*.link_type"))) == 1

    with ProjectStore.open_project(proj) as store:
        _assert_manifest_v1(proj)
        assert (proj / "project.sqlite.pre_migrate.bak").is_file()
        _assert_zero_link_type_sidecars(proj)

        cfg = store.read_config()
        assert cfg["schema_version"] == "1.0.0"
        parsed_cfg = ProjectConfigV1.model_validate(cfg)
        assert parsed_cfg.sources[0].path == "sources/people.parquet"
        assert parsed_cfg.sources[0].parquet_path == "sources/people.parquet"

        stage_state = store.get_stage_state()
        assert set(stage_state) == ALL_STAGE_NAMES

        pool_pq = proj / "pairs" / "0123456789abcdef" / "pool" / "review_pool_v1.parquet"
        assert read_pool_link_type(pool_pq) == ("dedupe_only", 42)
        schema_meta = pq.read_schema(pool_pq).metadata or {}
        assert schema_meta.get(POOL_META_KEY) == b"dedupe_only|42"

        con = store.get_duckdb_connection()
        assert con.execute("SELECT COUNT(*) FROM src_people").fetchone() == (4,)
        assert con.execute("SELECT COUNT(*) FROM clusters").fetchone() == (4,)
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (2,)

        with store.get_sqlite_session() as sess:
            meta = sess.get(Meta, 1)
            assert meta is not None
            assert meta.schema_version == "1.3.0"
            assert isinstance(meta.table_counts_json, dict)

            mv = sess.get(ModelVersion, "v1")
            assert mv is not None
            assert mv.settings_json["link_type"] == "dedupe_only"
            assert mv.settings_json["__fuse_splink_version"] == "5.0.0"
            assert mv.metrics_json["schema_version"] == "1.0.0"
            assert mv.metrics_json["f1"] == pytest.approx(0.91)
            assert mv.lineage_json["schema_version"] == "1.0.0"

            cps = sess.query(JobCheckpoint).order_by(JobCheckpoint.id).all()
            assert [c.output_path for c in cps] == [
                "sources/people.parquet",
                "pairs/0123456789abcdef/pool/review_pool_v1.parquet",
            ]
            assert all("\\" not in c.output_path for c in cps)

            lc_rows = sess.execute(
                text("SELECT unique_id_l, unique_id_r, clerical_match_score FROM labels_current")
            ).fetchall()
            assert len(lc_rows) == 2

            sess.add(ClusterTombstone(old_cluster_id="c1", new_cluster_id="c2", event_type="merge", batch_id="b0"))
            sess.commit()
            assert sess.query(ClusterTombstone).count() == 1

    # Reopen is idempotent
    with ProjectStore.open_project(proj) as store2:
        _assert_manifest_v1(proj)
        _assert_zero_link_type_sidecars(proj)
        assert store2.read_config()["schema_version"] == "1.0.0"


@pytest.mark.integration
def test_v03_and_v04_multi_link_migrations_lossless(tmp_path: Path) -> None:
    """Verify v0.3.0 and v0.4.0 multi-source link_only fixtures migrate cleanly to 1.0.0."""
    cases = [
        (V03_ROOT / "multi_link", "v03_multi_link", ("src_crm", "src_erp"), "fedcba9876543210", 101, "1.0.0"),
        (V04_ROOT / "multi_link", "v04_multi_link", ("src_alpha", "src_beta"), "5555666677778888", 77, "1.1.0"),
    ]
    for src_dir, name, expected_views, bhash, expected_seed, expected_lineage_ver in cases:
        proj = _copy_fixture(src_dir, tmp_path / name)
        with ProjectStore.open_project(proj) as store:
            _assert_manifest_v1(proj)
            _assert_zero_link_type_sidecars(proj)
            cfg = ProjectConfigV1.model_validate(store.read_config())
            assert cfg.link_mode == "link_only"
            assert cfg.seed == expected_seed
            assert all("\\" not in (s.path or "") for s in cfg.sources)
            assert set(store.get_stage_state()) == ALL_STAGE_NAMES

            pool_pq = proj / "pairs" / bhash / "pool" / "review_pool_v1.parquet"
            assert read_pool_link_type(pool_pq) == ("link_only", expected_seed)

            con = store.get_duckdb_connection()
            for vname in expected_views:
                assert vname in store.hydrated_views
                assert con.execute(f'SELECT COUNT(*) FROM "{vname}"').fetchone() == (3,)
            assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (2,)

            with store.get_sqlite_session() as sess:
                mv = sess.get(ModelVersion, "v1")
                assert mv is not None
                assert mv.settings_json["link_type"] == "link_only"
                assert mv.metrics_json["schema_version"] == "1.0.0"
                assert mv.lineage_json["schema_version"] == expected_lineage_ver


@pytest.mark.integration
def test_v04_single_dedupe_and_incremental_bridge_migration(tmp_path: Path) -> None:
    """Verify v0.4.0 single_dedupe and incremental_bridge fixtures upgrade cleanly and preserve bridge resolutions."""
    sd_proj = _copy_fixture(V04_ROOT / "single_dedupe", tmp_path / "v04_sd")
    with ProjectStore.open_project(sd_proj) as store:
        _assert_manifest_v1(sd_proj)
        _assert_zero_link_type_sidecars(sd_proj)
        assert store.get_table_count("src_people") == 4
        pool_pq = sd_proj / "pairs" / "1111222233334444" / "pool" / "review_pool_v1.parquet"
        assert read_pool_link_type(pool_pq) == ("dedupe_only", 42)
        assert upcast_project_config(store.read_config()).schema_version == "1.0.0"

    inc_proj = _copy_fixture(V04_ROOT / "incremental_bridge", tmp_path / "v04_inc")
    with ProjectStore.open_project(inc_proj) as store:
        _assert_manifest_v1(inc_proj)
        _assert_zero_link_type_sidecars(inc_proj)
        with store.get_sqlite_session() as sess:
            bridges = sess.query(BridgeResolution).order_by(BridgeResolution.id).all()
            assert len(bridges) == 2
            assert (bridges[0].id, bridges[0].status, bridges[0].resolution_action, bridges[0].target_cluster_id) == (
                "br_1",
                "resolved",
                "merge",
                "c1",
            )
            assert (bridges[1].id, bridges[1].status, bridges[1].candidate_cluster_ids_json) == (
                "br_2",
                "pending",
                ["c2", "c3"],
            )
            mv = sess.get(ModelVersion, "v1")
            assert mv is not None
            assert mv.metrics_json["schema_version"] == "1.0.0"
            assert mv.metrics_json["drift_telemetry"]["batch_id"] == "inc_job_1"
            sess.add(
                ClusterTombstone(old_cluster_id="c2", new_cluster_id="c1", event_type="merge", batch_id="inc_job_1")
            )
            sess.commit()
            assert sess.query(ClusterTombstone).count() == 1


@pytest.mark.integration
def test_v04_corrupt_and_missing_parquet_views_emit_structured_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify corrupt and missing Parquet views log structured hydrate_views warnings without crashing open_project."""
    proj = _copy_fixture(V04_ROOT / "corrupt_missing_view", tmp_path / "v04_corrupt")
    with (
        caplog.at_level(logging.WARNING, logger="fused_engine.storage.view_hydration"),
        ProjectStore.open_project(proj) as store,
    ):
        _assert_manifest_v1(proj)
        assert "src_good_people" in store.hydrated_views
        assert "clusters" in store.hydrated_views
        assert "src_corrupt_people" not in store.hydrated_views
        assert "src_missing_people" not in store.hydrated_views
        assert "norm_corrupt" not in store.hydrated_views
        con = store.get_duckdb_connection()
        assert con.execute("SELECT COUNT(*) FROM src_good_people").fetchone() == (3,)
        assert con.execute("SELECT COUNT(*) FROM clusters").fetchone() == (3,)

    warned_views = {
        rec.__dict__["structured_data"]["view"]
        for rec in caplog.records
        if isinstance(rec.__dict__.get("structured_data"), dict) and "view" in rec.__dict__["structured_data"]
    }
    assert {"src_corrupt_people", "src_missing_people", "norm_corrupt"} <= warned_views


@pytest.mark.integration
def test_fail_closed_rollback_on_backup_and_mid_migration_sql_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify byte-identical rollback of project.sqlite on pre-migration backup failure AND mid-migration SQL failure."""
    # Case 1: Injected pre-migration backup failure
    proj_bak = _copy_fixture(V04_ROOT / "single_dedupe", tmp_path / "fail_backup")
    db_bak = proj_bak / "project.sqlite"
    manifest_bak = proj_bak / MANIFEST_FILENAME
    pre_db_bytes = db_bak.read_bytes()
    pre_manifest_bytes = manifest_bak.read_bytes()

    monkeypatch.setattr(
        sdb, "backup_sqlite", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left"))
    )
    with pytest.raises(FuseProblemError) as bak_exc:
        ProjectStore.open_project(proj_bak)
    assert bak_exc.value.code == "MIGRATION_BACKUP_FAILED"
    assert db_bak.read_bytes() == pre_db_bytes
    assert manifest_bak.read_bytes() == pre_manifest_bytes
    assert not (proj_bak / "project.sqlite.pre_migrate.bak").exists()
    monkeypatch.undo()

    # Case 2: Injected mid-migration SQL failure inside MIGRATIONS['1.3.0']
    proj_sql = _copy_fixture(V04_ROOT / "single_dedupe", tmp_path / "fail_mid_sql")
    db_sql = proj_sql / "project.sqlite"
    manifest_sql = proj_sql / MANIFEST_FILENAME
    pre_sql_db_bytes = db_sql.read_bytes()
    pre_sql_manifest_bytes = manifest_sql.read_bytes()
    orig_m13 = sdb.MIGRATIONS["1.3.0"]

    def _boom_m13(conn: Any) -> None:
        orig_m13(conn)
        conn.execute(text("THIS IS INVALID SQL TO FORCE MID-MIGRATION ROLLBACK"))

    monkeypatch.setitem(sdb.MIGRATIONS, "1.3.0", _boom_m13)
    with pytest.raises(OperationalError):
        ProjectStore.open_project(proj_sql)
    monkeypatch.undo()

    assert db_sql.read_bytes() == pre_sql_db_bytes
    assert manifest_sql.read_bytes() == pre_sql_manifest_bytes
    assert (proj_sql / "project.sqlite.pre_migrate.bak").is_file()
    raw = sqlite3.connect(f"{db_sql.resolve().as_uri()}?mode=ro", uri=True)
    try:
        assert raw.execute("SELECT schema_version FROM meta WHERE id = 1").fetchone() == ("1.2.0",)
        assert (
            raw.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='cluster_tombstones'").fetchone()
            is None
        )
    finally:
        raw.close()


@pytest.mark.integration
def test_fail_closed_rejection_on_newer_format_and_schema_versions_zero_mutation(tmp_path: Path) -> None:
    """Verify format_version 2.0.0 and SQLite schema_version 2.0.0 fail closed with zero byte mutation."""
    # Case 1: manifest format_version 2.0.0
    proj_fmt = _copy_fixture(V04_ROOT / "single_dedupe", tmp_path / "future_format_v2")
    manifest_p = proj_fmt / MANIFEST_FILENAME
    manifest_p.write_text(
        json.dumps({"format_version": "2.0.0", "app_version": "2.0.0", "schema_version": "2.0.0"}, indent=2) + "\n",
        encoding="utf-8",
    )
    db_p = proj_fmt / "project.sqlite"
    pre_db = db_p.read_bytes()
    pre_mf = manifest_p.read_bytes()

    with pytest.raises(FuseProblemError) as fmt_exc:
        ProjectStore.open_project(proj_fmt)
    assert fmt_exc.value.status_code == 409
    assert fmt_exc.value.code == "PROJECT_FORMAT_NEWER_THAN_APP"
    assert db_p.read_bytes() == pre_db
    assert manifest_p.read_bytes() == pre_mf

    # Case 2: SQLite schema_version 2.0.0 (even with manifest at 1.0.0) -> zero DB mutation, zero dir creation, zero temp sweep
    proj_sch = _copy_fixture(V04_ROOT / "single_dedupe", tmp_path / "future_schema_v2")
    (proj_sch / MANIFEST_FILENAME).write_text(
        json.dumps({"format_version": "1.0.0", "app_version": "2.0.0", "schema_version": "2.0.0"}, indent=2) + "\n",
        encoding="utf-8",
    )
    temp_keep = proj_sch / "temp" / "keep.txt"
    temp_keep.parent.mkdir(parents=True, exist_ok=True)
    temp_keep.write_text("do-not-sweep", encoding="utf-8")
    absent_dirs = ("models", "libraries", "exports", "logs")
    assert all(not (proj_sch / d).exists() for d in absent_dirs)
    db_s = proj_sch / "project.sqlite"
    con = sqlite3.connect(str(db_s))
    try:
        con.execute("UPDATE meta SET schema_version = '2.0.0' WHERE id = 1")
        con.commit()
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        con.close()
    for suf in ("-wal", "-shm"):
        Path(f"{db_s}{suf}").unlink(missing_ok=True)
    pre_db_s = db_s.read_bytes()

    with pytest.raises(FuseProblemError) as sch_exc:
        ProjectStore.open_project(proj_sch)
    assert sch_exc.value.status_code == 409
    assert sch_exc.value.code == "PROJECT_SCHEMA_NEWER_THAN_APP"
    assert db_s.read_bytes() == pre_db_s
    assert temp_keep.read_text(encoding="utf-8") == "do-not-sweep"
    assert all(not (proj_sch / d).exists() for d in absent_dirs)


@pytest.mark.integration
def test_v05_to_v1_format_upgrade_creates_backup_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify v0.5.0 (already SQLite 1.3.0) -> 1.0.0 format upgrade creates pre_migrate.bak and fails closed on backup error."""
    proj = tmp_path / "v05_already_130"
    with ProjectStore.open_project(proj, project_name="V05 Legacy") as st0:
        cfg = {**st0.read_config(), "schema_version": "0.5.0"}
        st0.write_config(cfg)
        pool_pq = proj / "pairs" / "abcd1234abcd1234" / "pool" / "review_pool_v1.parquet"
        pool_pq.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            V04_ROOT / "single_dedupe" / "pairs" / "1111222233334444" / "pool" / "review_pool_v1.parquet", pool_pq
        )
        pool_pq.with_suffix(".link_type").write_text("dedupe_only|42", encoding="utf-8")
    (proj / MANIFEST_FILENAME).write_text(
        json.dumps({"format_version": "0.5.0", "app_version": "0.5.0", "schema_version": "1.3.0"}, indent=2) + "\n",
        encoding="utf-8",
    )
    (proj / "project.sqlite.pre_migrate.bak").unlink(missing_ok=True)
    db_p = proj / "project.sqlite"
    mf_p = proj / MANIFEST_FILENAME
    pre_db = db_p.read_bytes()
    pre_mf = mf_p.read_bytes()

    monkeypatch.setattr(
        sdb, "backup_sqlite", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left"))
    )
    with pytest.raises(FuseProblemError) as exc_info:
        ProjectStore.open_project(proj)
    assert exc_info.value.code == "MIGRATION_BACKUP_FAILED"
    assert db_p.read_bytes() == pre_db
    assert mf_p.read_bytes() == pre_mf
    assert pool_pq.with_suffix(".link_type").is_file()
    monkeypatch.undo()

    with ProjectStore.open_project(proj) as st_up:
        assert (proj / "project.sqlite.pre_migrate.bak").is_file()
        _assert_manifest_v1(proj)
        _assert_zero_link_type_sidecars(proj)
        assert st_up.read_config()["schema_version"] == "1.0.0"
        assert read_pool_link_type(pool_pq) == ("dedupe_only", 42)


@pytest.mark.integration
def test_portable_directory_move_invariance_after_migration(tmp_path: Path) -> None:
    """Verify migrated .fuse projects remain fully portable when copied to a brand-new directory path."""
    orig = _copy_fixture(V03_ROOT / "single_dedupe", tmp_path / "orig_location" / "dedupe.fuse")
    with ProjectStore.open_project(orig) as st_orig:
        st_orig.update_table_count("src_people", 4)
        _assert_manifest_v1(orig)

    moved = tmp_path / "relocated_nested" / "brand_new_path" / "dedupe_copy.fuse"
    shutil.copytree(orig, moved)
    shutil.rmtree(orig)

    with ProjectStore.open_project(moved) as st_moved:
        _assert_manifest_v1(moved)
        _assert_zero_link_type_sidecars(moved)
        assert st_moved.get_table_count("src_people") == 4
        assert {"src_people", "clusters", "scored_pairs"} <= set(st_moved.hydrated_views)
        con = st_moved.get_duckdb_connection()
        assert con.execute("SELECT COUNT(*) FROM src_people").fetchone() == (4,)
        assert con.execute("SELECT COUNT(*) FROM clusters").fetchone() == (4,)
        assert con.execute("SELECT COUNT(*) FROM scored_pairs").fetchone() == (2,)

        ctx_ing = JobContext("j_v03_ing", "import", {}, st_moved, threading.Event())
        ctx_sc = JobContext("j_v03_sc", "score_full", {}, st_moved, threading.Event())
        assert ctx_ing.is_checkpoint_done("convert", "people") is True
        assert ctx_sc.is_checkpoint_done("pool", "0_0") is True

        cfg = ProjectConfigV1.model_validate(st_moved.read_config())
        assert cfg.sources[0].path == "sources/people.parquet"
        assert "orig_location" not in json.dumps(st_moved.read_config())


@pytest.mark.integration
def test_corrupt_legacy_pool_parquet_and_sidecar_do_not_brick_project_open(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify corrupt review_pool Parquet (ArrowInvalid) or non-UTF8 .link_type sidecar logs warning without bricking open_project()."""
    proj = _copy_fixture(V04_ROOT / "single_dedupe", tmp_path / "corrupt_pool_v04")
    pool_dir = proj / "pairs" / "1111222233334444" / "pool"
    corrupt_pq = pool_dir / "review_pool_v1.parquet"
    corrupt_sidecar = corrupt_pq.with_suffix(".link_type")
    corrupt_pq.write_bytes(b"TRUNCATED_NOT_PARQUET")
    corrupt_sidecar.write_text("dedupe_only|42", encoding="utf-8")
    bad_utf8_sidecar = pool_dir / "review_pool_v2.link_type"
    bad_utf8_sidecar.write_bytes(b"\xff\xfe\xfd")

    caplog.set_level("WARNING", logger="fused_engine.storage.manifest")
    with ProjectStore.open_project(proj) as st:
        _assert_manifest_v1(proj)
        assert st.read_config()["schema_version"] == "1.0.0"
        assert corrupt_sidecar.is_file()
        assert bad_utf8_sidecar.is_file()
    warn_msgs = [r.getMessage() for r in caplog.records]
    assert any("review_pool_v1.link_type" in m for m in warn_msgs)
    assert any("review_pool_v2.link_type" in m for m in warn_msgs)
