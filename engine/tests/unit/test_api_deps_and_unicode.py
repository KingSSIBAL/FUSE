"""Unit tests for API deps helpers (reconcile_link_type, persist_project_seed, save_config_models, write_safe_text_export, verify_token) and Unicode digit guards."""

from __future__ import annotations

import concurrent.futures
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi import HTTPException
from starlette.responses import Response

import fused_engine.predict as pred_mod
import fused_engine.storage.database as db_mod
import fused_engine.storage.models as models_mod
import fused_engine.storage.store as store_mod
import fused_engine.training as train_mod
from fused_engine.api.deps import (
    find_scored_source,
    lookup_model_version,
    persist_project_seed,
    read_config_models,
    save_config_models,
    verify_token,
    write_safe_text_export,
)
from fused_engine.api.routers.review import split_pair_id
from fused_engine.app import create_app
from fused_engine.cache import cache, invalidate_cache_sync
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.context import JobContext
from fused_engine.schemas import BlockingRule, ComparisonConfig, ComparisonLevel, MacroDefinition, MacroStep
from fused_engine.sqlutil import reconcile_link_type
from fused_engine.storage.store import find_pool_parquets, find_scored_parquets

if TYPE_CHECKING:
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore

_UNICODE_DIGITS: tuple[str, ...] = ("¹", "²", "³", "٣", "v¹", "v²", "v٣")


def _write_dummy_scored_parquet(temp_project_store: ProjectStore) -> None:
    scored_dir = temp_project_store.project_dir / "pairs" / "scored" / "v0001"
    scored_dir.mkdir(parents=True, exist_ok=True)
    table = pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [2.5]})
    pq.write_table(table, scored_dir / "part_0.parquet")

    pool_dir = temp_project_store.project_dir / "pairs" / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, pool_dir / "review_pool_v0001.parquet")


@pytest.mark.parametrize("bad_ver", _UNICODE_DIGITS)
def test_deps_unicode_digits_do_not_crash(temp_project_store: ProjectStore, bad_ver: str) -> None:
    # Arrange
    _write_dummy_scored_parquet(temp_project_store)

    # Act
    scored_files = find_scored_parquets(temp_project_store, bad_ver, fallback_any=False)
    pool_files = find_pool_parquets(temp_project_store, bad_ver, fallback_any=False)
    scored_src = find_scored_source(temp_project_store, bad_ver, fallback_any=False, include_pool=True)
    with temp_project_store.get_sqlite_session() as sess:
        mv = lookup_model_version(sess, bad_ver)

    # Assert
    assert scored_files == []
    assert pool_files == []
    assert scored_src is None
    assert mv is None
    assert len(find_scored_parquets(temp_project_store, "1", fallback_any=False)) == 1
    assert len(find_pool_parquets(temp_project_store, "v1", fallback_any=False)) == 1


@pytest.mark.parametrize("bad_id", ["¹:a:b", "a:¹:²", "¹:²:³"])
def test_split_pair_id_unicode_digits_do_not_crash(bad_id: str) -> None:
    # Act
    result = split_pair_id(bad_id, single_source=True)

    # Assert
    assert result is not None
    assert len(result) == 4


@pytest.mark.parametrize("bad_port", ["¹", "²", "٣", "8000¹"])
def test_create_app_ignores_non_ascii_frontend_port(monkeypatch: pytest.MonkeyPatch, bad_port: str) -> None:
    # Arrange
    monkeypatch.setenv("FUSE_DEV_MODE", "1")
    monkeypatch.setenv("FUSED_FRONTEND_PORT", bad_port)

    # Act
    app = create_app(defer_warmup=False)

    # Assert
    assert app is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_ver", _UNICODE_DIGITS)
async def test_get_cluster_detail_unicode_version_returns_non_5xx(
    client: AsyncClient, temp_project_store: ProjectStore, bad_ver: str
) -> None:
    # Arrange
    _write_dummy_scored_parquet(temp_project_store)

    # Act
    resp = await client.get("/api/v1/outputs/clusters/0", params={"model_version": bad_ver})

    # Assert
    assert resp.status_code < 500
    assert resp.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_ver", _UNICODE_DIGITS)
async def test_get_cluster_detail_unicode_cluster_id_and_version_returns_non_5xx(
    client: AsyncClient, temp_project_store: ProjectStore, bad_ver: str
) -> None:
    # Arrange
    _write_dummy_scored_parquet(temp_project_store)

    # Act
    resp = await client.get(f"/api/v1/outputs/clusters/{bad_ver}", params={"model_version": bad_ver})

    # Assert
    assert resp.status_code < 500
    assert resp.status_code == 404


@pytest.mark.parametrize("bad_ver", _UNICODE_DIGITS)
def test_storage_training_and_predict_unicode_digits_do_not_crash(
    temp_project_store: ProjectStore, bad_ver: str
) -> None:
    """Verify ASCII-digit guards in models, database, store, training, and predict never raise ValueError on Unicode digits."""
    # Arrange
    scored_dir = temp_project_store.project_dir / "pairs" / "deadbeef" / "scored" / bad_ver
    scored_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [1.0]}), scored_dir / "part_0.parquet"
    )
    by_ver: dict[str, str] = {}

    # Act
    canon = models_mod.canonical_model_version_id(bad_ver)
    vt = db_mod._vtuple(f"1.{bad_ver}.0")
    vk = store_mod._ver_key(Path(bad_ver))
    store_mod._bind_ver(by_ver, "", bad_ver, "SELECT 1")
    vn = train_mod._ver_num(bad_ver)
    cands = train_mod._version_dir_candidates(bad_ver)
    with temp_project_store.get_sqlite_session() as s:
        s.add(models_mod.ModelVersion(version=bad_ver, kind="em", settings_json={}))
        s.flush()
        mv_new = train_mod._insert_model_version(s, {}, {"kind": "em"})
        new_ver = mv_new.version
    train_mod._sync_activated_store(
        temp_project_store, models_mod.ModelVersion(version=bad_ver, kind="em", settings_json={})
    )
    ctx = JobContext("j_u", "score_full", {}, temp_project_store, threading.Event())
    pred_mod._restore_scored_pairs_count(
        ctx, temp_project_store.project_dir, "deadbeef", {"active_model_version": bad_ver}
    )

    # Assert
    assert canon == bad_ver
    assert vt == (1, 0, 0)
    assert vk == (0, 0, bad_ver)
    assert by_ver == {}
    assert vn == 0
    assert cands == [bad_ver]
    assert new_ver == "v1"
    assert temp_project_store.get_table_count("scored_pairs") == 1


@pytest.mark.parametrize(
    ("stored_lt", "cfg_mode", "num_tables", "expected"),
    [
        ("link_only", "link_and_dedupe", 1, "dedupe_only"),
        ("link_and_dedupe", "link_only", 0, "dedupe_only"),
        (None, "link_only", 1, "dedupe_only"),
        ("dedupe_only", "link_only", 2, "link_only"),
        ("dedupe", "link_dedupe", 2, "link_and_dedupe"),
        ("dedupe_only", "dedupe", 2, "dedupe_only"),
        ("link_only", "link_and_dedupe", 2, "link_only"),
        ("link", "dedupe_only", 3, "link_only"),
        ("link_dedupe", "dedupe_only", 2, "link_and_dedupe"),
        (None, "link_only", 2, "link_only"),
        ("", "link_and_dedupe", 2, "link_and_dedupe"),
    ],
)
def test_reconcile_link_type_coercion_and_mapping_or_str_inputs(
    stored_lt: str | None, cfg_mode: str, num_tables: int, expected: str
) -> None:
    """Verify reconcile_link_type coerces 1-source vs multi-source link modes for both Mapping and raw str inputs."""
    cfg: dict[str, Any] = {"link_mode": cfg_mode}
    settings_dict: dict[str, Any] = {"link_type": stored_lt} if stored_lt is not None else {}

    assert reconcile_link_type(settings_dict, cfg, num_tables) == expected
    assert reconcile_link_type(stored_lt, cfg, num_tables) == expected


def test_persist_project_seed_change_detection_staleness_and_cache_invalidation(
    temp_project_store: ProjectStore,
) -> None:
    """Verify persist_project_seed handles unchanged/changed/zero/negative seeds, stage invalidation, and scoped cache eviction."""
    invalidate_cache_sync()

    @cache(expire=60, namespace="profile")
    def _prof_cached(x: int) -> int:
        return x

    @cache(expire=60, namespace="charts")
    def _chart_cached(x: int) -> int:
        return x

    @cache(expire=60, namespace="unrelated_seed_ns")
    def _other_cached(x: int) -> int:
        return x

    for st_name in (
        "ingest",
        "blocking",
        "comparisons",
        "training",
        "predict",
        "review",
        "dashboard",
        "outputs",
        "export",
    ):
        temp_project_store.mark_stage_done(st_name)

    _prof_cached(1)
    _chart_cached(1)
    _other_cached(1)

    # Unchanged default seed (42 -> 42): returns False, no staleness or cache eviction
    assert persist_project_seed(temp_project_store, 42) is False
    assert temp_project_store.read_config()["seed"] == 42
    assert temp_project_store.get_stage_state()["training"]["status"] == "done"
    r_prof = Response()
    _prof_cached(1, __fused_cache_response=r_prof)  # type: ignore[call-arg]
    assert r_prof.headers["x-fuse-cache"] == "HIT"

    # Changed seed (42 -> 123): returns True, invalidates downstream of comparisons, evicts profile & charts caches only
    assert persist_project_seed(temp_project_store, 123) is True
    assert temp_project_store.read_config()["seed"] == 123
    stages = temp_project_store.get_stage_state()
    assert stages["comparisons"]["status"] == "done"
    for dep in ("training", "predict", "review", "dashboard", "outputs", "export"):
        assert stages[dep]["status"] == "stale"
        assert "123" in str(stages[dep]["stale_reason"])

    r_prof_miss = Response()
    r_chart_miss = Response()
    r_other_hit = Response()
    _prof_cached(1, __fused_cache_response=r_prof_miss)  # type: ignore[call-arg]
    _chart_cached(1, __fused_cache_response=r_chart_miss)  # type: ignore[call-arg]
    _other_cached(1, __fused_cache_response=r_other_hit)  # type: ignore[call-arg]
    assert r_prof_miss.headers["x-fuse-cache"] == "MISS"
    assert r_chart_miss.headers["x-fuse-cache"] == "MISS"
    assert r_other_hit.headers["x-fuse-cache"] == "HIT"

    # Seed 0 boundary: persisted as 0 and subsequent 0 is a no-op
    assert persist_project_seed(temp_project_store, 0) is True
    assert temp_project_store.read_config()["seed"] == 0
    assert persist_project_seed(temp_project_store, 0) is False


def test_concurrent_save_config_models_and_persist_seed_preserve_all_sections(temp_project_store: ProjectStore) -> None:
    """Verify concurrent save_config_models and persist_project_seed calls serialize via store.update_config without lost updates."""
    barrier = threading.Barrier(4)
    rules = [BlockingRule(id="r1", rule_sql="l.fn = r.fn")]
    comps = [
        ComparisonConfig(
            output_column_name="fn",
            comparison_levels=[
                ComparisonLevel(label="null", sql_condition='"fn_l" IS NULL OR "fn_r" IS NULL', is_null_level=True),
                ComparisonLevel(label="exact", sql_condition='"fn_l" = "fn_r"', m_probability=0.9, u_probability=0.1),
                ComparisonLevel(label="else", sql_condition="ELSE", m_probability=0.1, u_probability=0.9),
            ],
        )
    ]
    macros = [
        MacroDefinition(id="m1", name="Trim", input_column="fn", output_column="fn", steps=[MacroStep(type="trim")])
    ]

    def _w_block() -> None:
        barrier.wait(timeout=5.0)
        save_config_models(temp_project_store, "blocking", rules)

    def _w_comp() -> None:
        barrier.wait(timeout=5.0)
        save_config_models(temp_project_store, "comparisons", comps)

    def _w_mac() -> None:
        barrier.wait(timeout=5.0)
        save_config_models(temp_project_store, "macros", macros)

    def _w_seed() -> None:
        barrier.wait(timeout=5.0)
        persist_project_seed(temp_project_store, 777)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(fn) for fn in (_w_block, _w_comp, _w_mac, _w_seed)]
        for fut in futs:
            fut.result(timeout=5.0)

    assert len(read_config_models(temp_project_store, "blocking", BlockingRule)) == 1
    assert len(read_config_models(temp_project_store, "comparisons", ComparisonConfig)) == 1
    assert len(read_config_models(temp_project_store, "macros", MacroDefinition)) == 1
    assert temp_project_store.read_config()["seed"] == 777


def test_verify_token_and_write_safe_text_export_delegation(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify H-03 direct verify_token edge cases and H-01 write_safe_text_export unified path guards + tmp cleanup."""
    monkeypatch.setenv("FUSED_TOKEN", "sec-123")
    assert verify_token(credentials=None, authorization="Bearer sec-123") is True
    for bad_auth in (None, "Basic abc", "Bearer   ", "Bearer \ud800"):
        with pytest.raises(HTTPException) as exc_auth:
            verify_token(credentials=None, authorization=bad_auth)
        assert exc_auth.value.status_code == 401
        assert exc_auth.value.headers == {"WWW-Authenticate": "Bearer"}

    rel_out = write_safe_text_export("exports/sub/rep.md", (".md",), "# ok\n", temp_project_store)
    assert rel_out == (temp_project_store.project_dir / "exports" / "sub" / "rep.md").resolve()
    assert rel_out.read_text(encoding="utf-8") == "# ok\n"

    ext_out = write_safe_text_export(str(tmp_path / "ext_dir" / "rep.md"), (".md",), "ext", temp_project_store)
    assert ext_out == (tmp_path / "ext_dir" / "rep.md").resolve()

    with pytest.raises(FuseProblemError) as exc_inproj:
        write_safe_text_export(
            str(temp_project_store.project_dir / "project.sqlite.md"), (".md",), "bad", temp_project_store
        )
    assert (exc_inproj.value.status_code, exc_inproj.value.code) == (422, "INVALID_EXPORT_DESTINATION")

    with (
        patch("fused_engine.sqlutil.replace_atomic", side_effect=OSError("swap_err")),
        pytest.raises(FuseProblemError) as exc_io,
    ):
        write_safe_text_export("fail.md", (".md",), "x", temp_project_store)
    assert exc_io.value.status_code == 422
    assert list((temp_project_store.project_dir / "exports").glob("*.tmp")) == []


def test_f120_require_col_enforces_identifier_rule_for_unique_id_columns() -> None:
    """Verify F-120: require_col rejects spaces/hyphens/leading digits on unique ID columns while still allowing them on regular columns."""
    from fused_engine.api.deps import require_col

    # Act / Assert: valid unique ID columns accepted
    for good_uid in ("unique_id", "__row", "person_id", "ID_1", "a" * 128):
        assert require_col(good_uid, "unique ID column") == good_uid

    # Act / Assert: non-identifier unique ID columns rejected with 400 INVALID_COLUMN_NAME
    for bad_uid in ("record-id", "record id", "123id", "rec.id", " uid ", "a" * 129):
        with pytest.raises(FuseProblemError) as exc_uid:
            require_col(bad_uid, "unique ID column")
        assert (exc_uid.value.status_code, exc_uid.value.code) == (400, "INVALID_COLUMN_NAME")

    # Act / Assert: regular data/mapping columns still allow spaces and hyphens
    assert require_col("First Name", "column") == "First Name"
    assert require_col("Record-ID", "mapping column") == "Record-ID"


def test_f083_deps_find_pool_scored_and_mount_strictly_scope_active_blocking_hash(
    temp_project_store: ProjectStore,
) -> None:
    """Verify F-083: api.deps find_pool_parquets, find_scored_source, and mount_scored_table never leak artifacts from older blocking hashes."""
    from fused_engine.api.deps import mount_scored_table

    old_bh = "a" * 16
    new_bh = "b" * 16
    old_scored = temp_project_store.project_dir / "pairs" / old_bh / "scored" / "v0001"
    old_pool = temp_project_store.project_dir / "pairs" / old_bh / "pool"
    old_scored.mkdir(parents=True, exist_ok=True)
    old_pool.mkdir(parents=True, exist_ok=True)
    tbl = pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [4.0]})
    pq.write_table(tbl, old_scored / "part_0.parquet")
    pq.write_table(tbl, old_pool / "review_pool_v0001.parquet")

    temp_project_store.write_config(
        {**temp_project_store.read_config(), "active_blocking_hash": old_bh, "active_model_version": "v0001"}
    )
    assert len(find_pool_parquets(temp_project_store, "v0001", fallback_any=True)) == 1
    assert find_scored_source(temp_project_store, "v0001", fallback_any=True, include_pool=True) is not None

    # Switch active_blocking_hash to new_bh (no artifacts yet) + verify stale views cannot leak back
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "active_blocking_hash": new_bh, "active_model_version": "v0001"}
    )
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        f"CREATE OR REPLACE VIEW review_pool AS SELECT * FROM read_parquet('{(old_pool / 'review_pool_v0001.parquet').as_posix()}')"
    )

    assert find_pool_parquets(temp_project_store, "v0001", fallback_any=True) == []
    assert find_pool_parquets(temp_project_store, None, fallback_any=True) == []
    assert find_scored_parquets(temp_project_store, "v0001", fallback_any=True) == []
    assert find_scored_source(temp_project_store, "v0001", fallback_any=True, include_pool=True) is None
    assert find_scored_source(temp_project_store, None, fallback_any=True, include_pool=True) is None
    with mount_scored_table(con, temp_project_store, "v0001", fallback_any=True, include_pool=True) as (
        tbl_name,
        src_sql,
    ):
        assert (tbl_name, src_sql) == (None, None)


def test_deps_validation_auth_and_config_parsing_boundaries(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover api/deps.py store, token credentials, prob, require_ident/col, parse_config_models, and parse_blocking_rules."""
    from fastapi.security import HTTPAuthorizationCredentials

    from fused_engine.api.deps import (
        get_current_store,
        get_optional_store,
        parse_blocking_rules,
        parse_config_models,
        prob,
        require_col,
        require_ident,
        set_active_store,
    )

    prev = get_optional_store()
    try:
        set_active_store(None)
        with pytest.raises(HTTPException) as exc_none:
            get_current_store()
        assert exc_none.value.status_code == 409
        set_active_store(temp_project_store)
        assert get_current_store() is temp_project_store
    finally:
        set_active_store(prev)

    monkeypatch.setenv("FUSED_TOKEN", "tok-cred-1")
    creds_ok = HTTPAuthorizationCredentials(scheme="Bearer", credentials="tok-cred-1")
    assert verify_token(credentials=creds_ok, authorization=None) is True
    assert verify_token(credentials=None, authorization="bearer tok-cred-1") is True
    with pytest.raises(HTTPException):
        verify_token(credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials="wrong"), authorization=None)

    p_err = prob(422, "CODE_X", "detail_x", "fix_x", title="Title X")
    assert (p_err.status_code, p_err.code, p_err.title) == (422, "CODE_X", "Title X")

    assert require_ident("_ok_1", "source") == "_ok_1"
    for bad_id in (None, "", "1bad", "a-b", "a" * 129):
        with pytest.raises(FuseProblemError) as e_id:
            require_ident(bad_id, "source")
        assert (e_id.value.status_code, e_id.value.code) == (400, "INVALID_IDENTIFIER")

    assert require_col("a" * 256) == "a" * 256
    for bad_c in (None, "", "   ", "a" * 257, "bad\x00col"):
        with pytest.raises(FuseProblemError) as e_col:
            require_col(bad_c)
        assert (e_col.value.status_code, e_col.value.code) == (400, "INVALID_COLUMN_NAME")
    with pytest.raises(FuseProblemError):
        require_col("bad-uid", "unique_id")

    assert parse_config_models({"blocking": "not_list"}, "blocking", BlockingRule) == []
    r_inst = BlockingRule(id="r0", rule_sql="l.a = r.a")
    parsed_cfg = parse_config_models(
        {"blocking": [r_inst, {"id": "r1", "rule_sql": "l.b = r.b"}, {"bogus": 1}]}, "blocking", BlockingRule
    )
    assert [r.id for r in parsed_cfg] == ["r0", "r1"]

    assert parse_blocking_rules({"blocking": "bad"}) == []
    br_list = parse_blocking_rules(
        {
            "blocking": (
                r_inst,
                "l.c = r.c",
                {"sql": "l.d = r.d", "description": "d", "enabled": False, "arrays_to_explode": ["x", "", None, "y"]},
                {"blocking_rule": "l.e = r.e", "arrays_to_explode": "not_seq"},
                12345,
            )
        }
    )
    assert [(b.id, b.rule_sql, b.enabled, b.arrays_to_explode) for b in br_list] == [
        ("r0", "l.a = r.a", True, None),
        ("rule_2", "l.c = r.c", True, None),
        ("rule_3", "l.d = r.d", False, ["x", "y"]),
        ("rule_4", "l.e = r.e", True, None),
    ]


def test_deps_pagination_model_version_and_decided_labels(temp_project_store: ProjectStore) -> None:
    """Cover api/deps.py paginate_stmt, get_model_version, and count_decided_labels."""
    from sqlalchemy import func, select, text

    from fused_engine.api.deps import count_decided_labels, get_model_version, paginate_stmt
    from fused_engine.storage.models import Label, LabelSet, ModelVersion

    st = temp_project_store
    with st.get_sqlite_session() as s:
        s.add(LabelSet(id="ls1", name="GT", kind="human"))
        s.add_all(
            [
                ModelVersion(version="v0001", kind="em", settings_json={}, applied=False),
                ModelVersion(version="v0002", kind="em", settings_json={}, applied=True),
            ]
        )
        s.flush()
        s.add_all(
            [
                Label(
                    label_set_id="ls1",
                    uid_l="1",
                    src_l="a",
                    uid_r="2",
                    src_r="a",
                    clerical_match_score=1.0,
                    reviewer="human",
                    queue_source="queue",
                ),
                Label(
                    label_set_id="ls1",
                    uid_l="3",
                    src_l="a",
                    uid_r="4",
                    src_r="a",
                    clerical_match_score=None,
                    reviewer="human",
                    queue_source="queue",
                ),
            ]
        )
        s.commit()

        p1 = paginate_stmt(
            s,
            select(ModelVersion).order_by(ModelVersion.version),
            select(func.count(ModelVersion.version)),
            0,
            1,
            lambda mv: mv.version,
        )
        p2 = paginate_stmt(
            s,
            select(ModelVersion).order_by(ModelVersion.version),
            select(func.count(ModelVersion.version)),
            1,
            2,
            lambda mv: mv.version,
        )
        assert (p1.rows, p1.total, p1.next_offset) == (["v0001"], 2, 1)
        assert (p2.rows, p2.total, p2.next_offset) == (["v0002"], 2, None)

        assert get_model_version(s, "v0001") is not None
        active_mv = get_model_version(s, None)
        assert active_mv is not None
        assert active_mv.version == "v0002"
        with pytest.raises(HTTPException) as exc_404:
            get_model_version(s, "v9999")
        assert exc_404.value.status_code == 404

        assert count_decided_labels(s) == 1
        s.execute(text("DROP VIEW IF EXISTS labels_current"))
        assert count_decided_labels(s) == 1


def test_deps_mount_scored_table_and_mark_seed_stale(temp_project_store: ProjectStore) -> None:
    """Cover api/deps.py find_scored_source, mount_scored_table, and mark_seed_dependents_stale."""
    from fused_engine.api.deps import mark_seed_dependents_stale, mount_scored_table

    st = temp_project_store
    bh = "c" * 16
    scored_dir = st.project_dir / "pairs" / bh / "scored" / "v0002"
    scored_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"], "match_weight": [3.0]}), scored_dir / "p0.parquet"
    )
    st.write_config({**st.read_config(), "active_blocking_hash": bh, "active_model_version": "v0002"})
    assert "read_parquet(" in (find_scored_source(st, "v0002", fallback_any=False) or "")

    con = st.get_duckdb_connection()
    with mount_scored_table(con, st, "v0002", fallback_any=False) as (tbl_name, src_sql):
        assert tbl_name is not None
        assert tbl_name.startswith("_fuse_scored_")
        assert src_sql is not None
        assert src_sql.startswith("read_parquet(")
        assert con.execute(f'SELECT COUNT(*) FROM "{tbl_name}"').fetchone() == (1,)
    assert con.execute(f"SELECT COUNT(*) FROM duckdb_views() WHERE view_name = '{tbl_name}'").fetchone() == (0,)

    con.execute("CREATE OR REPLACE TABLE scored_custom AS SELECT '1' AS unique_id_l, '2' AS unique_id_r")
    with (
        patch("fused_engine.storage.store.find_scored_source_for_con", return_value='"scored_custom"'),
        mount_scored_table(con, st, None) as (tbl_direct, raw_src),
    ):
        assert (tbl_direct, raw_src) == ("scored_custom", '"scored_custom"')

    @cache(expire=60, namespace="profile")
    def _p_c(v: int) -> int:
        return v

    @cache(expire=60, namespace="charts")
    def _c_c(v: int) -> int:
        return v

    st.mark_stage_done("training")
    _p_c(1)
    _c_c(1)
    mark_seed_dependents_stale(st, 999, clear_caches=True)
    assert st.get_stage_state()["training"]["status"] == "stale"
    rp = Response()
    rc = Response()
    _p_c(1, __fused_cache_response=rp)  # type: ignore[call-arg]
    _c_c(1, __fused_cache_response=rc)  # type: ignore[call-arg]
    assert rp.headers["x-fuse-cache"] == "MISS"
    assert rc.headers["x-fuse-cache"] == "MISS"


def test_deps_fetch_records_by_uids_mappings_and_edge_cases(temp_project_store: ProjectStore) -> None:
    """Cover api/deps.py fetch_records_by_uids empty guards, config fallback, column mapping, __row, and NULL uids."""
    from fused_engine.api.deps import fetch_records_by_uids, get_optional_store, set_active_store

    st = temp_project_store
    con = st.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE src_people AS "
        "SELECT 1 AS __row, '10' AS mapped_pk, 'Ada' AS first_name "
        "UNION ALL SELECT 2, NULL, 'NullRow'"
    )
    con.execute("CREATE OR REPLACE TABLE src_org AS SELECT 1 AS __row, '20' AS __uid_top, 'Acme' AS org_name")
    cfg = {
        "unique_id_column_name": "__uid_top",
        "sources": [
            {
                "name": "people",
                "alias": "src_ppl_alias",
                "unique_id_col": "raw_pk",
                "columns": ["raw_pk", "first_name"],
                "mapping": {"raw_pk": "mapped_pk"},
            },
            {"name": "org", "columns": ["__uid_top", "org_name"]},
        ],
    }
    st.write_config({**st.read_config(), **cfg})

    assert fetch_records_by_uids(con, {}, ["10"]) == ({}, {}, "unique_id")
    assert fetch_records_by_uids(con, {"people": "src_people"}, ["", None]) == ({}, {}, "unique_id")

    prev = get_optional_store()
    try:
        set_active_store(None)
        assert fetch_records_by_uids(con, {"org": "src_org"}, ["20"]) == ({}, {}, "__row")
        set_active_store(SimpleNamespace(read_config=lambda: (_ for _ in ()).throw(RuntimeError("cfg_err"))))  # type: ignore[arg-type]
        assert fetch_records_by_uids(con, {"org": "src_org"}, ["20"]) == ({}, {}, "__row")
        set_active_store(st)
        by_key, by_uid, ucol = fetch_records_by_uids(
            con,
            {"ppl_alias": "src_people", "org": "src_org", "missing": "no_such_tbl"},
            ["10", "20"],
            skip_internal_cols=True,
        )
    finally:
        set_active_store(prev)

    assert ucol == "mapped_pk"
    assert by_key[("ppl_alias", "10")] == {"mapped_pk": "10", "first_name": "Ada"}
    assert "__row" not in by_key[("ppl_alias", "10")]
    assert by_key[("ppl_alias", "10")] == by_key[("src_people", "10")]
    assert by_uid["10"]["first_name"] == "Ada"
    assert by_uid["ppl_alias:10"]["first_name"] == "Ada"
    assert by_key[("org", "20")] == {"__uid_top": "20", "org_name": "Acme"}
    assert "None" not in by_uid

    _, _, ucol_internal_only = fetch_records_by_uids(
        con,
        {"only_int": "src_org"},
        ["20"],
        skip_internal_cols=True,
        cfg={"sources": [{"name": "only_int", "unique_id_col": "__row"}]},
    )
    assert ucol_internal_only == "__row"
    con.execute("CREATE OR REPLACE TABLE src_no_uid AS SELECT 'Ada' AS first_name")
    assert fetch_records_by_uids(con, {"no_uid": "src_no_uid"}, ["10"], cfg={"sources": [{"name": "no_uid"}]}) == (
        {},
        {},
        "first_name",
    )
