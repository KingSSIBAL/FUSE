"""Shared integration test fixtures and helpers."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any, cast

import pytest
import splink.comparison_library as cl

from fused_engine.jobs.context import JobContext
from fused_engine.jobs.manager import job_manager
from fused_engine.storage.models import Job
from fused_engine.storage.store import ProjectStore
from fused_engine.training import run_training_job

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    import duckdb


def default_people_comparisons(cols: tuple[str, ...] = ("first_name", "surname", "dob")) -> list[dict[str, Any]]:
    return [cast("dict[str, Any]", cast("Any", cl.ExactMatch(c).get_comparison("duckdb")).as_dict()) for c in cols]


def seed_people_project(
    store: ProjectStore,
    source_name: str = "people_records",
    *,
    norm_prefix: bool = False,
    link_mode: str = "dedupe_only",
) -> ProjectStore:
    tbl = f"norm_{source_name}" if norm_prefix else source_name
    store.get_duckdb_connection().execute(
        f"CREATE TABLE {tbl} (unique_id BIGINT, first_name VARCHAR, surname VARCHAR, dob VARCHAR, cluster INT); "
        f"INSERT INTO {tbl} VALUES "
        "(1,'John','Smith','1980-01-01',1),(2,'Jon','Smith','1980-01-01',1),"
        "(3,'Jane','Doe','1990-05-15',2),(4,'Jane','Doe','1990-05-15',2),"
        "(5,'Bob','Johnson','1975-11-20',3),(6,'Rob','Johnson','1975-11-20',3),"
        "(7,'Alice','Brown','1988-03-10',4),(8,'David','Wilson','1995-07-25',5)"
    )
    store.write_config(
        {
            **store.read_config(),
            "sources": [{"name": source_name}],
            "link_mode": link_mode,
            "blocking": ["l.surname = r.surname"],
            "comparisons": default_people_comparisons(),
        }
    )
    return store


def wait_for_job(store: ProjectStore, job_id: str, timeout: float = 15.0) -> Job:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with store.get_sqlite_session() as sess:
            if (job := sess.get(Job, job_id)) and job.status in ("done", "failed", "cancelled"):
                return job
        with job_manager._condition:
            job_manager._condition.wait(0.01)
    raise AssertionError(f"Job {job_id} timed out after {timeout}s")


async def wait_for_job_async(store: ProjectStore, job_id: str, timeout: float = 15.0) -> Job:
    return await asyncio.to_thread(wait_for_job, store, job_id, timeout)


def run_job_sync(
    store: ProjectStore,
    kind: str,
    params: dict[str, Any],
    runner: Callable[[JobContext], Any],
    job_id: str | None = None,
) -> Job:
    jid = job_id or f"sync_{kind}"
    with store.get_sqlite_session() as sess:
        if sess.get(Job, jid) is None:
            sess.add(Job(id=jid, kind=kind, status="running", params_json=params))
            sess.commit()
    runner(JobContext(job_id=jid, kind=kind, params=params, store=store, cancel_flag=threading.Event()))
    with store.get_sqlite_session() as sess:
        job = sess.get(Job, jid)
        assert job is not None
        return job


@pytest.fixture
def trained_people_store(tmp_path: Path) -> Generator[ProjectStore, None, None]:
    with ProjectStore.open_project(tmp_path / "trained_people_proj") as store:
        seed_people_project(store, "people_records", norm_prefix=True)
        em_params = {"kind": "em", "max_pairs": 1000, "seed": 42, "training_rule": "l.surname = r.surname"}
        run_job_sync(store, "train_em", em_params, run_training_job, job_id="j_em_init")
        yield store


@pytest.fixture
def synthetic_people_table(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> str:
    ephemeral_duckdb_con.execute(
        """
        CREATE TABLE input_synthetic (unique_id INT, first_name VARCHAR, surname VARCHAR, dob VARCHAR, city VARCHAR, email VARCHAR, cluster_id INT);
        INSERT INTO input_synthetic VALUES
            (1,'John','Smith','1985-04-12','London','john.smith@example.com',101),
            (2,'Jon','Smith','1985-04-12','London','jsmith@example.com',101),
            (3,'Jonathan','Smith','1985-04-12','London','john.smith@example.com',101),
            (4,'Alice','Walker','1990-11-23','Manchester','alice.w@example.com',102),
            (5,'Alice','Walker','1990-11-23','Manchester','awalker@example.com',102),
            (6,'Bob','Jones','1978-01-15','Bristol','bjones@example.com',103),
            (7,'Charlie','Brown','1992-06-30','Leeds','cbrown@example.com',104),
            (8,'David','Clark','1988-08-08','Birmingham','dclark@example.com',105);
        """
    )
    return "input_synthetic"


@pytest.fixture
def skewed_dataset_table(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> str:
    ephemeral_duckdb_con.execute(
        """
        CREATE TABLE input_skewed (unique_id INT, first_name VARCHAR, surname VARCHAR, dob VARCHAR, city VARCHAR, email VARCHAR);
        INSERT INTO input_skewed SELECT range, CASE WHEN range%2=0 THEN 'John' ELSE 'David' END, 'Smith', '1980-01-01', 'London', 'user'||range||'@example.com' FROM range(1,51);
        INSERT INTO input_skewed SELECT range, 'Alice', 'Jones', '1985-05-05', 'Manchester', 'user'||range||'@example.com' FROM range(51,81);
        INSERT INTO input_skewed SELECT range, NULL, NULL, NULL, NULL, NULL FROM range(81,91);
        INSERT INTO input_skewed SELECT range, '', '', '1999-12-31', 'Edinburgh', 'empty'||range||'@test.com' FROM range(91,101);
        """
    )
    return "input_skewed"
