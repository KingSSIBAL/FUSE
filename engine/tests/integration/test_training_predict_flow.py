"""Integration tests for iterative Stage 2 training (v1 -> v2 auto-apply), 2.4 cutoff, and round-gated retrain."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from sqlalchemy import select

from fused_engine.comparisons import list_builtin_templates
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound

from .conftest import wait_for_job_async

if TYPE_CHECKING:
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore


def _seed_person_template_project(store: ProjectStore) -> None:
    con = store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_people (unique_id INT, first_name VARCHAR, surname VARCHAR, dob VARCHAR, email VARCHAR); "
        "INSERT INTO src_people VALUES "
        "(1, 'John', 'Smith', '1980-01-01', 'john.smith@example.com'), "
        "(2, 'Jon', 'Smith', '1980-01-01', 'john.smith@example.com'), "
        "(3, 'Alice', 'Walker', '1992-05-12', 'alice.w@example.com'), "
        "(4, 'Alicia', 'Walker', '1992-05-12', 'alice.w@example.com'), "
        "(5, 'Bob', 'Jones', '1975-11-20', 'bob.j@example.com'), "
        "(6, 'Emma', 'Taylor', '1988-08-08', 'emma.t@example.com')"
    )
    person_tmpl = next(t for t in list_builtin_templates() if t.id == "person_template")
    store.write_config(
        {
            **store.read_config(),
            "sources": [{"name": "people"}],
            "link_mode": "dedupe_only",
            "blocking": [
                {"id": "r_sn", "rule_sql": "l.surname = r.surname"},
                {"id": "r_dob", "rule_sql": "l.dob = r.dob"},
            ],
            "comparisons": [c.model_dump() for c in person_tmpl.comparisons],
        }
    )


def _seed_review_round_labels(store: ProjectStore) -> None:
    with store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_it", name="IterHuman", kind="human"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_it",
                label_set_id="ls_it",
                model_in_version="v2",
                status="ready_to_retrain",
                record_ids_json=["1:2", "1:5"],
            )
        )
        s.flush()
        s.add_all(
            [
                Label(
                    label_set_id="ls_it",
                    round_id="rr_it",
                    uid_l="1",
                    src_l="people",
                    uid_r="2",
                    src_r="people",
                    clerical_match_score=1.0,
                    reviewer="r",
                    queue_source="uncertain",
                ),
                Label(
                    label_set_id="ls_it",
                    round_id="rr_it",
                    uid_l="1",
                    src_l="people",
                    uid_r="5",
                    src_r="people",
                    clerical_match_score=0.0,
                    reviewer="r",
                    queue_source="uncertain",
                ),
            ]
        )
        s.commit()


@pytest.mark.asyncio
async def test_iterative_stage2_training_predicts_v2_and_gates_round_retrain_until_apply(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify Stage 2 v2 training activates v2 (threshold 2.4) for predict while round retrain waits for /apply."""
    store = temp_project_store
    _seed_person_template_project(store)

    r_tr1 = await client.post("/api/v1/training/run", json={"kind": "em", "seed": 42})
    assert r_tr1.status_code == 202
    assert (await wait_for_job_async(store, r_tr1.json()["job_id"])).status == "done"

    r_tr2 = await client.post("/api/v1/training/run", json={"kind": "em", "seed": 101})
    assert r_tr2.status_code == 202
    assert (await wait_for_job_async(store, r_tr2.json()["job_id"])).status == "done"

    models_resp = (await client.get("/api/v1/training/models")).json()["rows"]
    by_ver = {m["version"]: m for m in models_resp}
    assert by_ver["v1"]["applied"] is False
    assert by_ver["v2"]["applied"] is True
    assert by_ver["v1"]["threshold_weight"] == pytest.approx(2.4)
    assert by_ver["v2"]["threshold_weight"] == pytest.approx(2.4)

    # Stage 2 selects the applied model version (v2, not stale v1) for predict & status
    active_ver = next(m["version"] for m in models_resp if m["applied"])
    assert active_ver == "v2"
    r_pred = await client.post(
        "/api/v1/predict",
        json={"model_version": active_ver, "mode": "full", "num_chunks": 1, "threshold_match_weight": -10.0},
    )
    assert r_pred.status_code == 202
    assert (await wait_for_job_async(store, r_pred.json()["job_id"])).status == "done"
    r_status = await client.get("/api/v1/predict/status")
    assert r_status.status_code == 200
    assert r_status.json()["model_version"] == "v2"
    assert r_status.json()["full_ready"] is True
    assert sorted(store.project_dir.glob("pairs/*/scored/v2/*.parquet"))
    assert not list(store.project_dir.glob("pairs/*/scored/v1/*.parquet"))

    # Review-round retrain produces v3 with applied=False until explicit /apply
    _seed_review_round_labels(store)

    r_retrain = await client.post("/api/v1/review/rounds/rr_it/retrain")
    assert r_retrain.status_code == 202
    assert (await wait_for_job_async(store, r_retrain.json()["job_id"])).status == "done"
    with store.get_sqlite_session() as s:
        applied_before = [
            m.version for m in s.scalars(select(ModelVersion).where(ModelVersion.applied.is_(True))).all()
        ]
        v3 = s.get(ModelVersion, "v3")
        assert applied_before == ["v2"]
        assert v3 is not None
        assert v3.applied is False

    apply_resp = await client.post("/api/v1/training/models/v3/apply")
    assert apply_resp.status_code == 200
    assert apply_resp.json()["version"] == "v3"
    assert apply_resp.json()["applied"] is True
    with store.get_sqlite_session() as s:
        applied_after = [m.version for m in s.scalars(select(ModelVersion).where(ModelVersion.applied.is_(True))).all()]
        assert applied_after == ["v3"]
