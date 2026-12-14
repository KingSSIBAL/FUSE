"""Unit tests for clerical label submission, CSV import, oracle auto-labeling, and DuckDB label table registration."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, cast

import duckdb
import pytest
import splink.comparison_library as cl
from sqlalchemy import select, text

import fused_engine.training as tr_mod
from fused_engine.api.routers.outputs import open_delta_relation
from fused_engine.api.routers.review import auto_label_round
from fused_engine.jobs.context import CancellableCursor, JobCancelledException, JobContext
from fused_engine.splink_layer import training as splink_training
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.storage.models import Job, Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from httpx import AsyncClient


@pytest.fixture
def t_store(tmp_path: Path) -> Generator[ProjectStore, None, None]:
    st = ProjectStore(tmp_path / "tproj")
    st.initialize_layout("Training Project")
    try:
        yield st
    finally:
        st.close()


def _exact(col: str) -> dict[str, Any]:
    return cast("dict[str, Any]", cast("Any", cl.ExactMatch(col).get_comparison("duckdb")).as_dict())


def _run_job(
    st: ProjectStore, jid: str, kind: str, p: dict[str, Any], fn: Callable[[JobContext], None] = tr_mod.run_training_job
) -> JobContext:
    with st.get_sqlite_session() as s:
        s.add(Job(id=jid, kind=kind, status="running", params_json=p))
        s.commit()
    ctx = JobContext(job_id=jid, kind=kind, params=p, store=st, cancel_flag=threading.Event())
    fn(ctx)
    return ctx


def _lbl(lid: str, ls: str, ul: str, ur: str, sc: float, src: str = "rp") -> Label:
    return Label(
        id=lid,
        label_set_id=ls,
        uid_l=ul,
        uid_r=ur,
        clerical_match_score=sc,
        src_l=src,
        src_r=src,
        reviewer="e",
        queue_source="al",
    )


def test_retrain_label_uid_type_casting_and_checkpoints(t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify A-04 VARCHAR and BIGINT label UID casting and retrain checkpoint recording."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE rp (unique_id VARCHAR, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO rp VALUES ('1','Alice','Smith'),('2','Alicia','Smith'),('3','Bob','Jones'),('4','Bob','Jones'); "
        "CREATE TABLE src_a (unique_id BIGINT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_a VALUES (101,'A','S'),(102,'A','S'),(103,'B','J');"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "rp"}],
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
            "seed": 777,
        }
    )

    with t_store.get_sqlite_session() as s:
        s.add_all(
            [LabelSet(id="ls_v", name="VarcharLS", kind="human"), LabelSet(id="ls_b", name="BigintLS", kind="human")]
        )
        s.flush()
        s.add_all(
            [
                _lbl("l1", "ls_v", "1", "2", 1.0, "rp"),
                _lbl("l2", "ls_v", "1", "3", 0.0, "rp"),
                _lbl("l3", "ls_v", "3", "4", 1.0, "rp"),
                _lbl("b1", "ls_b", "src_a:101", "src_a:102", 1.0, "src_a"),
                _lbl("b2", "ls_b", "src_a:101", "src_a:103", 0.0, "src_a"),
            ]
        )
        s.commit()

    ctx1 = _run_job(
        t_store,
        "j_rt_v",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_v"},
        tr_mod.run_retrain_round_job,
    )
    with t_store.get_sqlite_session() as s:
        from fused_engine.storage.models import JobCheckpoint

        ckpts = {
            cp.step: (cp.status, cp.output_path)
            for cp in s.scalars(select(JobCheckpoint).where(JobCheckpoint.job_id == ctx1.job_id)).all()
        }
    for step in ("estimate_m", "evaluate_thresholds", "save_model"):
        assert ckpts[step][0] == "done"
        assert ckpts[step][1].endswith("retrain_ckpt_j_rt_v.json")

    t_store.write_config({**t_store.read_config(), "sources": [{"name": "a"}], "comparisons": [_exact("sn")]})
    observed_types_and_rows: list[tuple[list[tuple[Any, Any, float]], dict[str, str]]] = []
    orig_est = splink_training.estimate_m_from_pairwise_labels

    def _spy_est(lnk: Any, labels_table_name: str | None = None, **kw: Any) -> None:
        tbl = labels_table_name or kw["labels_table"]
        rows = con.execute(
            f'SELECT unique_id_l, unique_id_r, clerical_match_score FROM "{tbl}" ORDER BY unique_id_r'
        ).fetchall()
        dtypes = {str(r[0]): str(r[1]).upper() for r in con.execute(f'DESCRIBE "{tbl}"').fetchall()}
        observed_types_and_rows.append((rows, dtypes))
        orig_est(lnk, labels_table_name=tbl, **kw)

    monkeypatch.setattr(tr_mod, "estimate_m_from_pairwise_labels", _spy_est)
    _run_job(
        t_store,
        "j_rt_b",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_b"},
        tr_mod.run_retrain_round_job,
    )
    assert observed_types_and_rows[0][0] == [(101, 102, 1.0), (101, 103, 0.0)]
    assert observed_types_and_rows[0][1]["unique_id_l"] == "BIGINT"
    assert observed_types_and_rows[0][1]["unique_id_r"] == "BIGINT"


def test_label_positive_only_m_filter_and_model_rollback(t_store: ProjectStore) -> None:
    """Verify G-06 positive-only m-estimation filter and model rollback error guards."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id BIGINT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_a VALUES (101,'A','S'),(102,'A','S'),(103,'B','J'); "
        "CREATE TABLE mixed_lbl (unique_id_l BIGINT, unique_id_r BIGINT, clerical_match_score DOUBLE); "
        "INSERT INTO mixed_lbl VALUES (101, 102, 1.0), (101, 103, 0.0), (102, 103, 0.0); "
        "CREATE TABLE pos_lbl (unique_id_l BIGINT, unique_id_r BIGINT, clerical_match_score DOUBLE); "
        "INSERT INTO pos_lbl VALUES (101, 102, 1.0)"
    )
    lnk_mix = create_splink_linker(
        con,
        {"a": "src_a"},
        {
            "link_type": "dedupe_only",
            "comparisons": [_exact("sn")],
            "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
        },
        t_store.temp_dir,
    )
    lnk_pos = create_splink_linker(
        con,
        {"a": "src_a"},
        {
            "link_type": "dedupe_only",
            "comparisons": [_exact("sn")],
            "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
        },
        t_store.temp_dir,
    )
    lnk_mix = splink_training.estimate_m_from_pairwise_labels(lnk_mix, labels_table_name="mixed_lbl")
    lnk_pos = splink_training.estimate_m_from_pairwise_labels(lnk_pos, labels_table_name="pos_lbl")
    m_mix = next(
        lv.m_probability for lv in lnk_mix._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level
    )
    m_pos = next(
        lv.m_probability for lv in lnk_pos._settings_obj.comparisons[0].comparison_levels if not lv.is_null_level
    )
    assert m_mix is not None
    assert m_mix == pytest.approx(m_pos)
    assert m_mix > 0.5

    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=False),
                ModelVersion(version="v2", parent_version="v1", kind="labels", applied=True),
            ]
        )
        s.commit()
        with pytest.raises(tr_mod.ModelVersionNotFoundError, match="v999"):
            tr_mod.rollback_model_version(s, t_store, target_version="v999")
        rb = tr_mod.rollback_model_version(s, t_store, target_version="v1")
        assert rb.version == "v1"
        assert rb.applied is True
        assert t_store.read_config()["active_model_version"] == "v1"
        with pytest.raises(tr_mod.ModelVersionRollbackError, match="Cannot rollback root"):
            tr_mod.rollback_model_version(s, t_store, target_version=None)


@pytest.mark.asyncio
async def test_label_submission_import_and_oracle_auto_label(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify label submission, pairwise CSV import deduplication/validation, and round oracle auto-labeling."""
    ls_res = await client.post("/api/v1/review/label-sets", json={"name": "Clerical", "kind": "human"})
    assert ls_res.status_code in (200, 201)
    ls_id = ls_res.json()["id"]

    sub_res = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": ls_id,
            "uid_l": "1",
            "src_l": "s",
            "uid_r": "2",
            "src_r": "s",
            "clerical_match_score": 1.0,
            "scores_visible": False,
        },
    )
    assert sub_res.status_code in (200, 201)

    hdr = "unique_id_l,unique_id_r,clerical_match_score"
    (tmp_path / "bad_score.csv").write_text(f"{hdr}\n1,2,5.0\n", encoding="utf-8")
    assert (
        await client.post("/api/v1/review/labels/import", json={"file_path": str(tmp_path / "bad_score.csv")})
    ).json()["code"] == "INVALID_LABEL_SCORE"

    (tmp_path / "conflict.csv").write_text(f"{hdr}\n10,20,1.0\n10,20,0.0\n", encoding="utf-8")
    assert (
        await client.post("/api/v1/review/labels/import", json={"file_path": str(tmp_path / "conflict.csv")})
    ).status_code == 422

    (tmp_path / "dedup.csv").write_text(f"{hdr}\n10,20,1.0\n10,20,1.0\n", encoding="utf-8")
    imp = (await client.post("/api/v1/review/labels/import", json={"file_path": str(tmp_path / "dedup.csv")})).json()
    assert imp["imported_count"] == 1
    assert imp["skipped_count"] == 1

    cp_lbl = tmp_path / "cp_labels.csv"
    cp_lbl.write_bytes(f"{hdr},note\n30,40,1.0,“€100”\n".encode("cp1252"))
    imp_cp = (await client.post("/api/v1/review/labels/import", json={"file_path": str(cp_lbl)})).json()
    assert imp_cp["imported_count"] == 1
    assert list(temp_project_store.temp_dir.glob("fused_enc_*")) == []

    cp_delta = tmp_path / "cp_delta.csv"
    cp_delta.write_bytes("unique_id,name,amt\n99,José François,“€100”\n".encode("cp1252"))
    with open_delta_relation(temp_project_store.get_duckdb_connection(), temp_project_store, str(cp_delta)) as drel:
        assert drel.fetchall() == [(99, "José François", "“€100”")]
        assert len(list(temp_project_store.temp_dir.glob("fused_enc_*"))) == 1
    assert list(temp_project_store.temp_dir.glob("fused_enc_*")) == []

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE st (unique_id VARCHAR, cluster VARCHAR); INSERT INTO st VALUES ('1','c1'),('2','c1')")
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "st", "unique_id": "unique_id", "truth_col": "cluster"}],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=True),
                LabelSet(id="ls_sim", name="Sim", kind="simulation"),
                ReviewRound(
                    id="rnd_1",
                    label_set_id="ls_sim",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["st:1:st:2"],
                ),
            ]
        )
        s.commit()
    auto = await client.post("/api/v1/review/rounds/rnd_1/auto-label")
    assert auto.status_code == 200
    assert auto.json()["status"] == "ready_to_retrain"


@pytest.mark.asyncio
async def test_submit_label_resolves_existing_model_version_variants(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify submit_label links '1'/'v1' to existing 'v0001' without creating a duplicate ModelVersion row."""
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [LabelSet(id="ls_mv", name="MV", kind="human"), ModelVersion(version="v0001", kind="em", applied=True)]
        )
        s.commit()

    for idx, mv in enumerate(("1", "v1"), start=1):
        res = await client.post(
            "/api/v1/review/labels",
            json={
                "label_set_id": "ls_mv",
                "uid_l": str(idx),
                "src_l": "s",
                "uid_r": str(idx + 10),
                "src_r": "s",
                "clerical_match_score": 1.0,
                "model_version": mv,
            },
        )
        assert res.status_code in (200, 201)

    fallback_res = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": "ls_mv",
            "uid_l": "99",
            "src_l": "s",
            "uid_r": "100",
            "src_r": "s",
            "clerical_match_score": 0.0,
            "model_version": "2",
        },
    )
    assert fallback_res.status_code in (200, 201)

    with temp_project_store.get_sqlite_session() as s:
        versions = sorted(s.scalars(select(ModelVersion.version)).all())
        labels = s.scalars(select(Label).where(Label.label_set_id == "ls_mv")).all()
    assert versions == ["v0001"]
    assert sorted(lbl.model_version or "" for lbl in labels) == ["", "v0001", "v0001"]


def test_asymmetric_sources_retrain_widens_string_pk(t_store: ProjectStore) -> None:
    """Verify asymmetric sources (one unique_id_col, one default unique_id) widen labels to VARCHAR on retrain."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_left (left_pk INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_left VALUES (1, 'Alice', 'Smith'), (2, 'Bob', 'Jones'); "
        "CREATE TABLE src_right (unique_id VARCHAR, left_pk INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_right VALUES ('r1', 99, 'Alice', 'Smith'), ('r2', 98, 'Alicia', 'Smith'), ('r3', 97, 'Bob', 'Jones');"
    )
    cfg = {
        **t_store.read_config(),
        "sources": [{"name": "left", "unique_id_col": "left_pk"}, {"name": "right"}],
        "link_mode": "link_only",
        "blocking": ["l.sn = r.sn"],
        "comparisons": [_exact("sn"), _exact("fn")],
        "seed": 42,
    }
    t_store.write_config(cfg)

    _run_job(t_store, "j_as_tr", "train_em", {"kind": "em"})
    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_asym", name="AsymLS", kind="human"))
        s.flush()
        s.add_all(
            [
                Label(
                    id="la1",
                    label_set_id="ls_asym",
                    uid_l="1",
                    uid_r="r1",
                    src_l="left",
                    src_r="right",
                    clerical_match_score=1.0,
                    reviewer="e",
                    queue_source="al",
                ),
                Label(
                    id="la2",
                    label_set_id="ls_asym",
                    uid_l="1",
                    uid_r="r2",
                    src_l="left",
                    src_r="right",
                    clerical_match_score=0.0,
                    reviewer="e",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

    _run_job(
        t_store,
        "j_as_rt",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_asym"},
        tr_mod.run_retrain_round_job,
    )
    lbl_tbl = tr_mod._register_labels_table(
        con,
        {"left": "src_left", "right": "src_right"},
        cfg,
        {"unique_id_column_name": "left_pk"},
        "ls_asym_direct",
        [
            {
                "unique_id_l": "1",
                "source_dataset_l": "left",
                "unique_id_r": "r1",
                "source_dataset_r": "right",
                "clerical_match_score": 1.0,
            },
            {
                "unique_id_l": "1",
                "source_dataset_l": "left",
                "unique_id_r": "r2",
                "source_dataset_r": "right",
                "clerical_match_score": 0.0,
            },
        ],
    )
    try:
        desc = {str(r[0]): str(r[1]).upper() for r in con.execute(f"DESCRIBE {lbl_tbl}").fetchall()}
        direct_rows = con.execute(f"SELECT left_pk_l, left_pk_r FROM {lbl_tbl} ORDER BY left_pk_r").fetchall()
    finally:
        con.execute(f"DROP TABLE IF EXISTS {lbl_tbl}")

    with t_store.get_sqlite_session() as s:
        assert s.get(ModelVersion, "v2") is not None
    assert desc["left_pk_l"] == "VARCHAR"
    assert desc["left_pk_r"] == "VARCHAR"
    assert direct_rows == [("1", "r1"), ("1", "r2")]


def test_alt_uid_override_retrain_preserves_varchar_pk(t_store: ProjectStore) -> None:
    """Verify unique_id_column_name='alt_id' (VARCHAR) is not cast using sources[*].unique_id_col (INT)."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_left (unique_id INT, alt_id VARCHAR, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_left VALUES (10, 'L1', 'Alice', 'Smith'), (20, 'L2', 'Bob', 'Jones'); "
        "CREATE TABLE src_right (unique_id INT, alt_id VARCHAR, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_right VALUES (30, 'R1', 'Alice', 'Smith'), (40, 'R2', 'Alicia', 'Smith');"
    )
    cfg = {
        **t_store.read_config(),
        "sources": [{"name": "left", "unique_id_col": "unique_id"}, {"name": "right", "unique_id_col": "unique_id"}],
        "unique_id_column_name": "alt_id",
        "link_mode": "link_only",
        "blocking": ["l.sn = r.sn"],
        "comparisons": [_exact("sn"), _exact("fn")],
        "seed": 42,
    }
    t_store.write_config(cfg)

    _run_job(t_store, "j_alt_tr", "train_em", {"kind": "em"})
    with t_store.get_sqlite_session() as s:
        mv1 = s.get(ModelVersion, "v1")
        assert mv1 is not None
        assert mv1.settings_json["unique_id_column_name"] == "alt_id"
        s.add(LabelSet(id="ls_alt", name="AltLS", kind="human"))
        s.flush()
        s.add_all(
            [
                Label(
                    id="lalt1",
                    label_set_id="ls_alt",
                    uid_l="L1",
                    uid_r="R1",
                    src_l="left",
                    src_r="right",
                    clerical_match_score=1.0,
                    reviewer="e",
                    queue_source="al",
                ),
                Label(
                    id="lalt2",
                    label_set_id="ls_alt",
                    uid_l="L1",
                    uid_r="R2",
                    src_l="left",
                    src_r="right",
                    clerical_match_score=0.0,
                    reviewer="e",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

    _run_job(
        t_store,
        "j_alt_rt",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_alt"},
        tr_mod.run_retrain_round_job,
    )
    lbl_tbl = tr_mod._register_labels_table(
        con,
        {"left": "src_left", "right": "src_right"},
        cfg,
        {"unique_id_column_name": "alt_id"},
        "ls_alt_direct",
        [
            {
                "unique_id_l": "L1",
                "source_dataset_l": "left",
                "unique_id_r": "R1",
                "source_dataset_r": "right",
                "clerical_match_score": 1.0,
            },
            {
                "unique_id_l": "L1",
                "source_dataset_l": "left",
                "unique_id_r": "R2",
                "source_dataset_r": "right",
                "clerical_match_score": 0.0,
            },
        ],
    )
    try:
        desc = {str(r[0]): str(r[1]).upper() for r in con.execute(f"DESCRIBE {lbl_tbl}").fetchall()}
        direct_rows = con.execute(f"SELECT alt_id_l, alt_id_r FROM {lbl_tbl} ORDER BY alt_id_r").fetchall()
    finally:
        con.execute(f"DROP TABLE IF EXISTS {lbl_tbl}")

    with t_store.get_sqlite_session() as s:
        assert s.get(ModelVersion, "v2") is not None
    assert desc["alt_id_l"] == "VARCHAR"
    assert desc["alt_id_r"] == "VARCHAR"
    assert direct_rows == [("L1", "R1"), ("L1", "R2")]


def test_register_labels_and_retrain_case_insensitive_source_map(t_store: ProjectStore) -> None:
    """Verify _register_labels_table and run_retrain_round_job map differently cased label sources to input_tables keys."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE norm_Sales_A (unique_id INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO norm_Sales_A VALUES (1, 'Alice', 'Smith'), (2, 'Bob', 'Jones'); "
        "CREATE TABLE norm_Sales_B (unique_id INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO norm_Sales_B VALUES (1, 'Alice', 'Smith'), (2, 'Alicia', 'Smith'), (3, 'Bob', 'Jones');"
    )
    cfg = {
        **t_store.read_config(),
        "sources": [{"name": "Sales_A"}, {"name": "Sales_B"}],
        "link_mode": "link_only",
        "blocking": ["l.sn = r.sn"],
        "comparisons": [_exact("sn"), _exact("fn")],
        "seed": 42,
    }
    t_store.write_config(cfg)
    with t_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                applied=True,
                threshold_weight=0.0,
                settings_json={
                    "link_type": "link_only",
                    "unique_id_column_name": "unique_id",
                    "blocking_rules_to_generate_predictions": ["l.sn = r.sn"],
                    "comparisons": [_exact("sn"), _exact("fn")],
                },
            )
        )
        s.add(LabelSet(id="ls_ci", name="CaseInsensitiveSources", kind="human"))
        s.flush()
        s.add_all(
            [
                Label(
                    id="lci1",
                    label_set_id="ls_ci",
                    uid_l="sales_a:1",
                    uid_r="NORM_SALES_B:1",
                    src_l="sales_a",
                    src_r="norm_sales_b",
                    clerical_match_score=1.0,
                    reviewer="e",
                    queue_source="al",
                ),
                Label(
                    id="lci2",
                    label_set_id="ls_ci",
                    uid_l="1",
                    uid_r="2",
                    src_l="src_sales_a",
                    src_r="SALES_B",
                    clerical_match_score=0.0,
                    reviewer="e",
                    queue_source="al",
                ),
            ]
        )
        s.commit()

    lbl_tbl = tr_mod._register_labels_table(
        con,
        {"Sales_A": "norm_Sales_A", "Sales_B": "norm_Sales_B"},
        cfg,
        None,
        "ls_ci_direct",
        [
            {
                "unique_id_l": "sales_a:1",
                "source_dataset_l": "sales_a",
                "unique_id_r": "NORM_SALES_B:1",
                "source_dataset_r": "norm_sales_b",
                "clerical_match_score": 1.0,
            }
        ],
    )
    try:
        mapped_rows = con.execute(
            f"SELECT unique_id_l, source_dataset_l, unique_id_r, source_dataset_r FROM {lbl_tbl}"
        ).fetchall()
    finally:
        con.execute(f"DROP TABLE IF EXISTS {lbl_tbl}")

    _run_job(
        t_store,
        "j_rt_ci",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_ci"},
        tr_mod.run_retrain_round_job,
    )

    assert mapped_rows == [(1, "Sales_A", 1, "Sales_B")]
    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        assert mv2.metrics_json["f1"] > 0.0
        fn_match = next(
            lv
            for lv in mv2.settings_json["comparisons"][1]["comparison_levels"]
            if '"fn_l" = "fn_r"' in lv["sql_condition"]
        )
        assert fn_match["m_probability"] > 0.5


def test_register_labels_alias_unicode_split_and_whitespace_default() -> None:
    """Verify _register_labels_table maps cfg sources aliases, strips whitespace before default fallback, and avoids Unicode prefix-slice corruption."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE NORM_Sales_A (unique_id VARCHAR); CREATE TABLE SRC_Ist (unique_id VARCHAR); CREATE TABLE solo (unique_id INT)"
        )
        cfg_ms = {"sources": [{"name": "Sales_A", "alias": "Legacy_CRM"}, {"name": "i\u0307st", "alias": "Istanbul"}]}
        rows_ms = [
            {
                "unique_id_l": "NORM_Legacy_CRM:PK_1",
                "source_dataset_l": "  Legacy_CRM  ",
                "unique_id_r": "\u0130st:42",
                "source_dataset_r": "  \u0130st  ",
                "clerical_match_score": 1.0,
            },
            {
                "unique_id_l": "i\u0307st:99",
                "source_dataset_l": "SRC_Istanbul",
                "unique_id_r": "SRC_Sales_A:PK_2",
                "source_dataset_r": "NORM_SALES_A",
                "clerical_match_score": 0.0,
            },
        ]
        t_ms = tr_mod._register_labels_table(
            con, {"Sales_A": "NORM_Sales_A", "i\u0307st": "SRC_Ist"}, cfg_ms, None, "ls_alias_uni", rows_ms
        )
        got_ms = con.execute(
            f"SELECT unique_id_l, source_dataset_l, unique_id_r, source_dataset_r FROM {t_ms}"
        ).fetchall()
        t_single = tr_mod._register_labels_table(
            con,
            {"solo": "solo"},
            {"sources": [{"name": "solo"}]},
            None,
            "ls_ws_def",
            [
                {
                    "unique_id_l": "solo:7",
                    "source_dataset_l": "   ",
                    "unique_id_r": "8",
                    "source_dataset_r": None,
                    "clerical_match_score": 1.0,
                }
            ],
        )
        got_single = con.execute(
            f"SELECT unique_id_l, source_dataset_l, unique_id_r, source_dataset_r FROM {t_single}"
        ).fetchall()

        assert got_ms == [("PK_1", "Sales_A", "42", "i\u0307st"), ("PK_2", "Sales_A", "99", "i\u0307st")]
        assert got_single == [(7, "solo", 8, "solo")]
    finally:
        con.close()


def test_canonical_dedup_unsure_suppression_colon_pk_and_multi_source_token_parse(t_store: ProjectStore) -> None:
    """Verify canonical label dedup before None-drop, native colon PK preservation, and multi-source colon pair token parsing."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_orders (unique_id VARCHAR, fn VARCHAR); "
        "INSERT INTO src_orders VALUES ('orders:1001', 'Ada'), ('orders:1002', 'Ada'), ('orders:1003', 'Bob'); "
        "CREATE TABLE src_erp (unique_id VARCHAR, fn VARCHAR); "
        "INSERT INTO src_erp VALUES ('erp:2001', 'Ada'), ('vend:2002', 'Bob');"
    )
    cfg = {
        **t_store.read_config(),
        "sources": [{"name": "orders"}, {"name": "erp"}],
        "link_mode": "link_and_dedupe",
        "comparisons": [_exact("fn")],
        "blocking": ['l."fn" = r."fn"'],
    }
    t_store.write_config(cfg)

    lbl_rows: list[dict[str, Any]] = [
        {
            "unique_id_l": "erp:2001",
            "source_dataset_l": "ERP",
            "unique_id_r": "orders:1001",
            "source_dataset_r": "orders",
            "clerical_match_score": None,
            "_prio": 0,
        },
        {
            "unique_id_l": "orders:1001",
            "source_dataset_l": "orders",
            "unique_id_r": "erp:2001",
            "source_dataset_r": "erp",
            "clerical_match_score": 1.0,
            "_prio": 1,
        },
        {
            "unique_id_l": "orders:orders:1002",
            "source_dataset_l": "orders",
            "unique_id_r": "orders:1001",
            "source_dataset_r": "src_orders",
            "clerical_match_score": 1.0,
        },
        {
            "unique_id_l": "orders:1001",
            "source_dataset_l": "orders",
            "unique_id_r": "orders:1002",
            "source_dataset_r": "orders",
            "clerical_match_score": 0.0,
        },
    ]
    tbl = tr_mod._register_labels_table(
        con, {"orders": "src_orders", "erp": "src_erp"}, cfg, None, "ls_colon_dedup", lbl_rows
    )
    try:
        got = con.execute(
            f"SELECT unique_id_l, source_dataset_l, unique_id_r, source_dataset_r, clerical_match_score FROM {tbl}"
        ).fetchall()
        assert got == [("orders:1001", "orders", "orders:1002", "orders", 1.0)]
    finally:
        con.execute(f"DROP TABLE IF EXISTS {tbl}")

    with t_store.get_sqlite_session() as s:
        s.add_all(
            [ModelVersion(version="v1", kind="em", applied=True), LabelSet(id="ls_tok", name="Tok", kind="human")]
        )
        s.flush()
        s.add(
            ReviewRound(
                id="rr_tok",
                label_set_id="ls_tok",
                model_in_version="v1",
                status="completed",
                record_ids_json=["orders:orders:1001:erp:vend:2002"],
            )
        )
        s.commit()

    assert tr_mod._parse_round_pair_token("orders:orders:1001:erp:vend:2002", "default", {"orders", "erp"}) == (
        "orders",
        "orders:1001",
        "erp",
        "vend:2002",
    )
    seen_pairs = tr_mod._collect_non_holdout_seen_pairs(t_store, "default")
    assert ("orders", "orders:1001", "erp", "vend:2002") in seen_pairs


def test_register_labels_table_propagates_cancellation(t_store: ProjectStore) -> None:
    """Verify _register_labels_table re-raises JobCancelledException and InterruptException during DESCRIBE instead of mis-typing unique_id."""
    con = t_store.get_duckdb_connection()
    con.execute("CREATE TABLE norm_can (unique_id INT, fn VARCHAR); INSERT INTO norm_can VALUES (1, 'A'), (2, 'B')")
    rows = [
        {
            "unique_id_l": "1",
            "source_dataset_l": "can",
            "unique_id_r": "2",
            "source_dataset_r": "can",
            "clerical_match_score": 1.0,
        }
    ]
    settings = {"unique_id_column_name": "unique_id"}

    ev = threading.Event()
    ev.set()
    cur = CancellableCursor(con, JobContext("j_lbl_can", "retrain_round", {}, t_store, ev))
    with pytest.raises(JobCancelledException):
        tr_mod._register_labels_table(cur, {"can": "norm_can"}, {}, settings, "ls_can_cur", rows)

    class _InterruptOnDescribe:
        def execute(self, sql: str, *args: Any) -> Any:
            if sql.startswith("DESCRIBE "):
                raise duckdb.InterruptException("interrupted DESCRIBE")
            return con.execute(sql, *args)

        def register(self, name: str, obj: Any) -> Any:
            return con.register(name, obj)

        def unregister(self, name: str) -> Any:
            return con.unregister(name)

    irq_con = _InterruptOnDescribe()
    with pytest.raises(duckdb.InterruptException, match="interrupted DESCRIBE"):
        tr_mod._register_labels_table(irq_con, {"can": "norm_can"}, {}, settings, "ls_can_irq", rows)
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name IN ('_labels_ls_can_cur', '_labels_ls_can_irq')"
        ).fetchall()
        == []
    )


def test_auto_label_skips_pair_ids_and_batches_anchor_scored_scans(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify auto_label_round skips scored_pairs for pair IDs and batch-fetches top-3 anchor candidates in one UNNEST+QUALIFY scan."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_a VALUES ('1', 'c1'), ('3', 'c3'), ('a:1:b:2', 'c_colon'), ('10', 'c_decoy'); "
        "CREATE TABLE src_b (unique_id VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_b VALUES ('1', 'c_wrong'), ('2', 'c1'), ('4', 'c_diff'), ('20', 'c1'), ('21', 'c1'), ('22', 'c1'), ('23', 'c_low'), ('900', 'c_colon'); "
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES "
        "('src_a', '1', 'src_b', '20', 5.0), ('src_a', '1', 'src_b', '21', 4.0), ('src_a', '1', 'src_b', '22', 3.0), ('src_a', '1', 'src_b', '23', 0.5), "
        "('src_b', '1', 'src_a', '10', 9.0), ('src_a', 'a:1:b:2', 'src_b', '900', 6.0)"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "a", "truth_col": "cluster"}, {"name": "b", "truth_col": "cluster"}],
        }
    )
    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_batch", name="BatchSet", kind="simulation"))
        s.add(
            ModelVersion(
                version="v0001",
                kind="em",
                blocking_hash="h_batch",
                applied=True,
                threshold_weight=0.0,
                settings_json={"link_type": "link_only"},
            )
        )
        s.add(
            ReviewRound(
                id="rr_pairs",
                label_set_id="ls_batch",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["src_a:1:src_b:2", "src_a:3:src_b:4"],
            )
        )
        s.add(
            ReviewRound(
                id="rr_mixed",
                label_set_id="ls_batch",
                model_in_version="v0001",
                status="in_progress",
                record_ids_json=["src_a:3:src_b:4", "src_a:1", "a:1:b:2"],
            )
        )
        s.commit()

    scored_queries: list[str] = []
    orig_get_cursor = t_store.get_duckdb_cursor

    class _SpyCursor:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            if "scored_pairs" in sql and "describe" not in sql.lower():
                scored_queries.append(sql)
            return self._inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(t_store, "get_duckdb_cursor", lambda: _SpyCursor(orig_get_cursor()))

    assert auto_label_round("rr_pairs", store=t_store).status == "ready_to_retrain"
    assert scored_queries == []
    with t_store.get_sqlite_session() as s:
        pair_scores = {
            (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r): lbl.clerical_match_score
            for lbl in s.scalars(select(Label).where(Label.round_id == "rr_pairs")).all()
        }
    assert pair_scores == {("src_a", "1", "src_b", "2"): 1.0, ("src_a", "3", "src_b", "4"): 0.0}

    scored_queries.clear()
    assert auto_label_round("rr_mixed", store=t_store).status == "ready_to_retrain"
    assert len(scored_queries) == 1
    assert "UNNEST" in scored_queries[0]
    assert "QUALIFY" in scored_queries[0]
    with t_store.get_sqlite_session() as s:
        mixed_scores = {
            (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r): lbl.clerical_match_score
            for lbl in s.scalars(select(Label).where(Label.round_id == "rr_mixed")).all()
        }
    assert mixed_scores == {
        ("src_a", "3", "src_b", "4"): 0.0,
        ("src_a", "1", "src_b", "20"): 1.0,
        ("src_a", "1", "src_b", "21"): 1.0,
        ("src_a", "1", "src_b", "22"): 1.0,
        ("src_a", "a:1:b:2", "src_b", "900"): 1.0,
    }


@pytest.mark.asyncio
async def test_sequential_label_import_appends_and_rejects_human_set_collision(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify sequential imports append to imported_labels via labels_current and 409 on human set name collisions."""
    b1 = tmp_path / "batch1.csv"
    b1.write_text("unique_id_l,unique_id_r,clerical_match_score\n1,2,1.0\n3,4,0.0\n", encoding="utf-8")
    r1 = await client.post("/api/v1/review/labels/import", json={"file_path": str(b1)})
    assert r1.status_code == 200
    assert r1.json()["imported_count"] == 2
    ls_id = r1.json()["label_set_id"]

    b2 = tmp_path / "batch2.csv"
    b2.write_text("unique_id_l,unique_id_r,clerical_match_score\n5,6,1.0\n", encoding="utf-8")
    r2 = await client.post("/api/v1/review/labels/import", json={"file_path": str(b2)})
    assert r2.status_code == 200
    assert r2.json()["label_set_id"] == ls_id
    assert r2.json()["imported_count"] == 1

    with temp_project_store.get_sqlite_session() as s:
        rows = s.execute(
            text(
                "SELECT unique_id_l, unique_id_r, clerical_match_score FROM labels_current WHERE label_set_id = :lsid"
            ),
            {"lsid": ls_id},
        ).all()
    assert {(str(r[0]), str(r[1])): float(r[2]) for r in rows} == {("1", "2"): 1.0, ("3", "4"): 0.0, ("5", "6"): 1.0}

    hum_ls = await client.post("/api/v1/review/label-sets", json={"name": "Clerical Human Set", "kind": "human"})
    assert hum_ls.status_code in (200, 201)
    r_conf = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(b2), "label_set_name": "Clerical Human Set"}
    )
    assert r_conf.status_code == 409
    assert r_conf.json()["code"] == "LABEL_SET_KIND_CONFLICT"

    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1_imp", kind="em", applied=True))
        s.add(
            ReviewRound(
                id="rr_hum_guard",
                label_set_id=hum_ls.json()["id"],
                model_in_version="v1_imp",
                status="in_progress",
                record_ids_json=["1:2"],
            )
        )
        s.commit()
    r_rid_conf = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(b2), "round_id": "rr_hum_guard"}
    )
    assert r_rid_conf.status_code == 409
    assert r_rid_conf.json()["code"] == "LABEL_SET_KIND_CONFLICT"


@pytest.mark.asyncio
async def test_review_oracle_and_worksheet_error_and_edge_branches(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify oracle truth errors/guards and worksheet export 404/422/existing-labels branches."""
    from unittest.mock import patch

    import fused_engine.api.routers.review_oracle.oracle as ora_mod

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_o (unique_id VARCHAR, fn VARCHAR, cluster VARCHAR); INSERT INTO src_o VALUES ('1','Ada',NULL),('2','Ada',NULL)"
    )
    assert ora_mod._find_truth_column(con, "src_o", configured_truth_col="__none__") is None
    assert ora_mod._batch_scored_candidates_with_sources(con, []) == {}
    assert ora_mod._batch_scored_candidates_with_sources(con, [("1", ["o"])]) == {}

    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "o", "unique_id_col": "unique_id", "truth_col": "cluster"}],
            "link_mode": "dedupe_only",
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_ora", name="Ora", kind="simulation"))
        s.add(ModelVersion(version="v1", kind="em", blocking_hash="h_o", applied=True))
        s.flush()
        s.add_all(
            [
                ReviewRound(
                    id="rr_null_t",
                    label_set_id="ls_ora",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["1:2"],
                ),
                ReviewRound(
                    id="rr_done",
                    label_set_id="ls_ora",
                    model_in_version="v1",
                    status="completed",
                    record_ids_json=["1:2"],
                ),
            ]
        )
        s.flush()
        s.add(
            Label(
                label_set_id="ls_ora",
                round_id="rr_null_t",
                uid_l="1",
                src_l="o",
                uid_r="2",
                src_r="o",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="manual",
            )
        )
        s.commit()

    # Worksheet 404, valid export with existing labels, and ValueError -> 422
    assert (await client.post("/api/v1/review/rounds/missing_rr/export-worksheet")).status_code == 404
    ws_csv = tmp_path / "ws.csv"
    r_ws = await client.post(
        "/api/v1/review/rounds/rr_null_t/export-worksheet", json={"destination_path": str(ws_csv), "format": "csv"}
    )
    assert r_ws.status_code == 200
    assert r_ws.json()["row_count"] == 1
    with patch("fused_engine.api.routers.review_oracle.worksheet.export_to_csv", side_effect=ValueError("bad_csv")):
        assert (
            await client.post(
                "/api/v1/review/rounds/rr_null_t/export-worksheet",
                json={"destination_path": str(ws_csv), "format": "csv"},
            )
        ).status_code == 422

    # Auto-label round state errors + truth explosion / invalid oracle / no truth matched
    assert (await client.post("/api/v1/review/rounds/missing_rr/auto-label")).status_code == 404
    assert (await client.post("/api/v1/review/rounds/rr_done/auto-label")).json()["code"] == "INVALID_ROUND_STATE"
    with patch(
        "fused_engine.api.routers.review.verify_truth_cluster_cardinality",
        side_effect=ValueError("TRUTH_CLUSTER_EXPLOSION boom"),
    ):
        assert (await client.post("/api/v1/review/rounds/rr_null_t/auto-label")).json()[
            "code"
        ] == "TRUTH_CLUSTER_EXPLOSION"
    with patch(
        "fused_engine.api.routers.review.verify_truth_cluster_cardinality", side_effect=ValueError("bad_oracle")
    ):
        assert (await client.post("/api/v1/review/rounds/rr_null_t/auto-label")).json()["code"] == "INVALID_ORACLE"

    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ReviewRound(
                id="rr_unm",
                label_set_id="ls_ora",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=["99:100"],
            )
        )
        s.commit()
    assert (await client.post("/api/v1/review/rounds/rr_unm/auto-label")).json()["code"] == "NO_TRUTH_LABELS_MATCHED"
    temp_project_store.update_config(
        lambda c: c.update({"sources": [{"name": "o", "unique_id_col": "unique_id", "truth_col": "__none__"}]})
    )
    assert (await client.post("/api/v1/review/rounds/rr_unm/auto-label")).json()["code"] == "MISSING_TRUTH_COLUMN"
