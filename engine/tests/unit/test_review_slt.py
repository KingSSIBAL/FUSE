"""Unit tests for slt.js iframe bridge, blind/holdout lock enforcement, and widened multi-source temp views."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
from typing import TYPE_CHECKING, Any, cast

import duckdb
import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl

import fused_engine.predict as pred_mod
import fused_engine.sqlutil as su
import fused_engine.training as tr_mod
from fused_engine.api.deps import set_active_store
from fused_engine.api.routers import charts as charts_router
from fused_engine.api.routers.review_tickets import get_tool_page, issue_tool_ticket
from fused_engine.jobs.context import CancellableCursor, JobCancelledException, JobContext
from fused_engine.splink_layer.slt_scoring import drop_temp_views, render_labelling_tool_html
from fused_engine.storage.models import Job, Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore

from .conftest import extract_script_bodies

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


def _raiser(exc: BaseException) -> Callable[..., Any]:
    def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise exc

    return _raise


def _eval_slt_bridge(html_text: str, nonce: str, msg_type: str) -> dict[str, Any]:
    bridge_js = extract_script_bodies(html_text)[-1]
    show_pred = "window.SHOW_SPLINK_PREDICTIONS = true" in html_text
    m = re.search(r"window\.pairwise_comparison_data_from_splink = (\[[\s\S]*?\]);", html_text)
    assert m is not None
    node_bin = shutil.which("node")
    assert node_bin is not None
    harness = (
        "let hidden = documentBodyInit; const banner = { style: { display: 'block' } }; "
        "global.document = { documentElement: { classList: { toggle() {} } }, body: { classList: { toggle(_c, f) { hidden = Boolean(f); } } }, "
        "getElementById: id => id === 'slt-blind-banner' ? banner : null, querySelector: () => null, querySelectorAll: () => [] }; "
        "const listeners = {}, posted = [], parentWin = { postMessage(p) { posted.push(p); } }; "
        f"global.window = {{ parent: parentWin, SHOW_SPLINK_PREDICTIONS: {json.dumps(show_pred)}, pairwise_comparison_data_from_splink: {m.group(1)}, addEventListener: (k, fn) => {{ listeners[k] = fn; }} }}; "
        f"{bridge_js}\n"
        "const initVis = window.FUSE_SCORES_VISIBLE; "
        "const nonSelf = window.pairwise_comparison_data_from_splink.filter(r => r && String(r.unique_id_l) !== String(r.unique_id_r)); "
        f"listeners.message({{ source: parentWin, data: {{ type: {json.dumps(msg_type)}, nonce: {json.dumps(nonce)}, scores_visible: true, visible: true }} }}); "
        "if (listeners.keydown) { "
        "listeners.keydown({ key: 'm', target: { tagName: 'TD' }, preventDefault() {} }); "
        "listeners.keydown({ key: 'ArrowRight', shiftKey: true, target: { tagName: 'TD' }, preventDefault() {} }); "
        "listeners.keydown({ key: 'm', target: { tagName: 'INPUT' }, preventDefault() {} }); "
        "listeners.keydown({ key: 'Escape', target: { tagName: 'INPUT' }, preventDefault() {} }); "
        "listeners.keydown({ key: 'z', ctrlKey: true, target: { tagName: 'DIV' }, preventDefault() {} }); "
        "listeners.keydown({ key: 'c', ctrlKey: true, target: { tagName: 'TD' }, preventDefault() {} }); "
        "} "
        "console.log(JSON.stringify({ initVis, afterVis: window.FUSE_SCORES_VISIBLE, hidden, banner: banner.style.display, nonSelf, hotkeys: posted.filter(x => x.type === 'FUSE.hotkey').map(x => x.key) }));"
    ).replace("documentBodyInit", json.dumps('class="scores-hidden"' in html_text))
    return cast(
        "dict[str, Any]",
        json.loads(
            subprocess.run([node_bin, "-e", harness], capture_output=True, text=True, check=True).stdout.strip()
        ),
    )


def test_slt_blind_mode_toggle_and_holdout_lock_enforcement() -> None:
    """Verify blind review mounts prediction DOM columns for postMessage reveal while holdout_locked strips scores and blocks reveal."""
    settings = {"link_type": "dedupe_only", "comparisons": [_exact("fn")]}
    rec = {
        "unique_id_l": "1",
        "unique_id_r": "2",
        "fn_l": "Alice",
        "fn_r": "Alicia",
        "match_weight": 4.2,
        "match_probability": 0.94,
        "tf_fn_l": 0.1,
        "bf_fn": 12.0,
    }

    blind_html = render_labelling_tool_html([rec], settings, nonce="blind_ok_1234567890", show_predictions=False)
    assert '<div id="observablehq-show_splink_predictions_in_interface"></div>' in blind_html
    assert "Blind Review Mode Active — Model predictions hidden (press B or toggle Blind Mode to reveal)" in blind_html
    assert "window.SHOW_SPLINK_PREDICTIONS = true" in blind_html
    assert '<body class="scores-hidden">' in blind_html
    assert "const FUSE_HOLDOUT_LOCKED = false;" in blind_html
    blind_res = _eval_slt_bridge(blind_html, "blind_ok_1234567890", "slt:set-scores-visible")
    assert {k: blind_res[k] for k in ("initVis", "afterVis", "hidden", "banner", "hotkeys")} == {
        "initVis": False,
        "afterVis": True,
        "hidden": False,
        "banner": "none",
        "hotkeys": ["m", "Escape", "mod+z"],
    }

    ho_html = render_labelling_tool_html(
        [rec], settings, nonce="ho_lock_1234567890", show_predictions=True, holdout_locked=True
    )
    assert '<div id="observablehq-show_splink_predictions_in_interface"></div>' not in ho_html
    assert "Blind Holdout Mode Locked — Model predictions hidden to prevent annotator bias" in ho_html
    assert "press B or toggle Blind Mode" not in ho_html
    assert "window.SHOW_SPLINK_PREDICTIONS = false" in ho_html
    assert '<body class="scores-hidden">' in ho_html
    assert "const FUSE_HOLDOUT_LOCKED = true;" in ho_html
    m = re.search(r"window\.pairwise_comparison_data_from_splink = (\[[\s\S]*?\]);", ho_html)
    assert m is not None
    non_self = [r for r in json.loads(m.group(1)) if str(r.get("unique_id_l")) != str(r.get("unique_id_r"))]
    assert len(non_self) > 0
    assert all(k not in non_self[0] for k in ("match_weight", "match_probability", "tf_fn_l", "bf_fn"))
    for mtype in ("slt:set-scores-visible", "toggle_scores"):
        ho_res = _eval_slt_bridge(ho_html, "ho_lock_1234567890", mtype)
        assert {k: ho_res[k] for k in ("initVis", "afterVis", "hidden", "banner")} == {
            "initVis": False,
            "afterVis": False,
            "hidden": True,
            "banner": "block",
        }
        assert ho_res["nonSelf"][0]["match_weight"] == 0
        assert ho_res["nonSelf"][0]["match_probability"] == 0.5


def _extract_slt_fn_src(rendered: str, name: str) -> str:
    m = re.search(rf"function _{name}\([^)]*\)\{{return\([\s\S]*?\n  \)\}}", rendered)
    assert m is not None, f"Missing _{name} in rendered SLT HTML"
    return m.group(0)


def test_slt_custom_unique_id_injects_column_name_in_cell_mapper(tmp_path: Path) -> None:
    """Verify patched slt.js maps, updates, and shades custom-UID rows without self-match borders, and fails fast on drift."""
    from fused_engine.splink_layer.slt_scoring import html_render

    settings = {"unique_id_column_name": "rec_id", "link_type": "dedupe_only", "comparisons": [_exact("fn")]}
    rec = {"rec_id_l": "1", "rec_id_r": "2", "fn_l": "Alice", "fn_r": "Alicia"}
    rendered = render_labelling_tool_html([rec], settings, nonce="cust_uid_1234567890", holdout_locked=True)
    mapper_src = _extract_slt_fn_src(rendered, "table_cells_d3_data_mapper")
    update_src = _extract_slt_fn_src(rendered, "form_oninput_update_value")
    shade_src = _extract_slt_fn_src(rendered, "shade_potential_match_cells")
    node_bin = shutil.which("node")
    assert node_bin is not None
    js = (
        f"{mapper_src}\n{update_src}\n{shade_src}\n"
        "const mapper = _table_cells_d3_data_mapper(() => true, 'rec_id'); "
        "const updater = _form_oninput_update_value(class {}); "
        "const shader = _shade_potential_match_cells({ rec_id: '1', fn: 'Alice' }, () => '#fff', ['fn'], () => '#fff', () => 0.2, () => '#00f', '4px', '1px', () => '', 'rec_id'); "
        "const row2 = { rec_id: '2', fn: 'Alicia', clerical_match_score: { value: 1.0 }, notes_input: { value: '' } }; "
        "const cells = mapper(row2); "
        "const scoreCell = cells.find(c => c._key === 'clerical_match_score'); "
        "const fnCell = cells.find(c => c._key === 'fn'); "
        "const el = { value: { '2': { rec_id: '2', fn: 'Alicia', clerical_match_score_value: 0.0 } }, dispatchEvent() {} }; "
        "updater(scoreCell, el); "
        "const runShade = (vals) => { const styles = {}; const sel = { style(k, v) { styles[k] = typeof v === 'function' ? v(fnCell) : v; return sel; } }; shader(fnCell, sel, { value: vals }); return styles; }; "
        "const selfOnly = runShade({ '2': { rec_id: '2', fn: 'Alicia', clerical_match_score_value: 1.0 } }); "
        "const withPeer = runShade({ '2': { rec_id: '2', fn: 'Alicia', clerical_match_score_value: 1.0 }, '3': { rec_id: '3', fn: 'Alicia', clerical_match_score_value: 1.0 } }); "
        "console.log(JSON.stringify({ rowUid: fnCell._row_uid, updatedScore: el.value['2'].clerical_match_score_value, selfHasBorder: Boolean(selfOnly['border-left'] || selfOnly.border || selfOnly['border-color']), peerHasBorder: Boolean(withPeer['border-left'] || withPeer.border || withPeer['border-color']) }));"
    )
    out = json.loads(subprocess.run([node_bin, "-e", js], capture_output=True, text=True, check=True).stdout.strip())
    assert out == {"rowUid": "2", "updatedScore": 1.0, "selfHasBorder": False, "peerHasBorder": True}
    assert (
        'define("table_cells_d3_data_mapper", ["splink_scores_filter","unique_id_column_name"], _table_cells_d3_data_mapper)'
        in rendered
    )
    assert (
        'define("shade_potential_match_cells", ["original_row","white_green_colour_scale_match_prob","columns_to_highlight_similarity","white_green_colour_scale","leven","white_blue_colour_scale","transitive_highlight_width","padding_with_highlight","score_to_truth_status","unique_id_column_name"], _shade_potential_match_cells)'
        in rendered
    )

    bad_dir = tmp_path / "bad_lt"
    bad_dir.mkdir()
    for fn in ("slt.js", "d3.js", "stdlib.js", "template.html"):
        (bad_dir / fn).write_text("// drifted", encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"Unexpected slt\.js format"):
        html_render._cached_slt_template_parts(str(bad_dir), False)


@pytest.mark.asyncio
async def test_get_tool_page_enforces_project_wide_holdout_lock(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify get_tool_page enforces holdout_locked across all rounds (and omitted round_id) while an active blind-locked holdout round exists."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_hl (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_hl VALUES ('1','A'),('2','A'),('3','B'),('4','B');"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); INSERT INTO scored_pairs VALUES ('3','hl','4','hl',5.5,0.97);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "hl"}],
            "link_mode": "dedupe_only",
            "comparisons": [_exact("fn")],
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=True),
                LabelSet(id="ls_ho", name="HO", kind="holdout"),
                LabelSet(id="ls_hu", name="HU", kind="human"),
                ReviewRound(
                    id="rr_ho",
                    label_set_id="ls_ho",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["hl:1:hl:2"],
                ),
                ReviewRound(
                    id="rr_hu",
                    label_set_id="ls_hu",
                    model_in_version="v1",
                    status="in_progress",
                    record_ids_json=["hl:3:hl:4"],
                ),
            ]
        )
        s.commit()

    params_list: tuple[dict[str, str | bool], ...] = (
        {"record_id": "hl:3:hl:4", "round_id": "rr_hu", "scores_visible": True},
        {"record_id": "hl:3:hl:4", "scores_visible": True},
    )
    for params in params_list:
        t_locked = (await client.get("/api/v1/review/tool-ticket", params=params)).json()
        pg_locked = await client.get(t_locked["url"], params={"scores_visible": True})
        assert pg_locked.status_code == 200
        assert "const FUSE_HOLDOUT_LOCKED = true;" in pg_locked.text
        assert '<body class="scores-hidden">' in pg_locked.text
        m = re.search(r"window\.pairwise_comparison_data_from_splink = (\[[\s\S]*?\]);", pg_locked.text)
        assert m is not None
        non_self = [r for r in json.loads(m.group(1)) if str(r.get("unique_id_l")) != str(r.get("unique_id_r"))]
        assert len(non_self) > 0
        assert all("match_weight" not in r and "match_probability" not in r for r in non_self)

    with temp_project_store.get_sqlite_session() as s:
        if (rr := s.get(ReviewRound, "rr_ho")) is not None:
            rr.status = "completed"
            s.commit()

    t_open = (
        await client.get(
            "/api/v1/review/tool-ticket", params={"record_id": "hl:3:hl:4", "round_id": "rr_hu", "scores_visible": True}
        )
    ).json()
    pg_open = await client.get(t_open["url"], params={"scores_visible": True})
    assert pg_open.status_code == 200
    assert "const FUSE_HOLDOUT_LOCKED = false;" in pg_open.text
    assert '<body class="scores-hidden">' not in pg_open.text


def test_slt_template_substitution_single_pass_blocks_nonce_leak_and_dead_event() -> None:
    """Verify single-pass @@{...} substitution keeps @@{fuse_nonce}/@@{splink_settings_data} in record data literal and removes dead event."""
    secret_nonce = "secret_nonce_9876543210"
    settings = {"link_type": "dedupe_only", "comparisons": [_exact("fn")]}
    rec = {
        "unique_id_l": "1",
        "unique_id_r": "2",
        "fn_l": "@@{fuse_nonce}",
        "fn_r": "@@{splink_settings_data}",
        "match_weight": 2.5,
        "match_probability": 0.85,
    }

    rendered = render_labelling_tool_html([rec], settings, nonce=secret_nonce, show_predictions=True)
    assert "slt:labels-exported" not in rendered
    m = re.search(r"window\.pairwise_comparison_data_from_splink = (\[[\s\S]*?\]);", rendered)
    assert m is not None
    assert secret_nonce not in m.group(1)
    parsed = json.loads(m.group(1))
    non_self = [r for r in parsed if str(r.get("unique_id_l")) != str(r.get("unique_id_r"))]
    assert len(non_self) > 0
    assert non_self[0]["fn_l"] == "@@{fuse_nonce}"
    assert non_self[0]["fn_r"] == "@@{splink_settings_data}"


def test_multisource_unaligned_training_retrain_and_linker_charts(t_store: ProjectStore) -> None:
    """Verify run_training_job, run_retrain_round_job, and _build_linker_chart align asymmetric/mismatched multi-source tables via widened temp views."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_left (unique_id INT, fn VARCHAR, sn VARCHAR, vec DOUBLE[3], only_l DATE); "
        "INSERT INTO src_left VALUES (1, 'Alice', 'Smith', [1.0, 2.0, 3.0], DATE '2020-01-01'), (2, 'Alice', 'Smith', [1.0, 2.0, 3.0], DATE '2020-01-02'), (3, 'Bob', 'Jones', [4.0, 5.0, 6.0], NULL); "
        "CREATE TABLE src_right (sn VARCHAR, unique_id VARCHAR, fn VARCHAR, vec DOUBLE[4], only_r INT); "
        "INSERT INTO src_right VALUES ('Smith', 'r1', 'Alice', [1.0, 2.0, 3.0, 4.0], 7), ('Smith', 'r2', 'Alicia', [1.0, 2.0, 3.0, 4.0], 8), ('Jones', 'r3', 'Bob', [5.0, 6.0, 7.0, 8.0], 9);"
    )
    fn_tf = cast(
        "dict[str, Any]",
        cast("Any", cl.ExactMatch("fn").configure(term_frequency_adjustments=True).get_comparison("duckdb")).as_dict(),
    )
    vec_cmp = cast(
        "dict[str, Any]", cast("Any", cl.ArrayIntersectAtSizes("vec", [2]).get_comparison("duckdb")).as_dict()
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "left"}, {"name": "right"}],
            "link_mode": "link_only",
            "blocking": ["l.sn = r.sn", "l.fn = r.fn"],
            "comparisons": [fn_tf, _exact("sn"), vec_cmp],
            "seed": 42,
        }
    )

    _run_job(t_store, "j_ms_tr", "train_em", {"kind": "em"})
    with t_store.get_sqlite_session() as s:
        mv1 = s.get(ModelVersion, "v1")
        assert mv1 is not None
        assert mv1.applied is True
        s.add(LabelSet(id="ls_ms", name="MultiSourceLS", kind="human"))
        s.flush()
        s.add_all(
            [
                Label(
                    id="lm1",
                    label_set_id="ls_ms",
                    uid_l="1",
                    uid_r="r1",
                    src_l="left",
                    src_r="right",
                    clerical_match_score=1.0,
                    reviewer="e",
                    queue_source="al",
                ),
                Label(
                    id="lm2",
                    label_set_id="ls_ms",
                    uid_l="3",
                    uid_r="r1",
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
        "j_ms_rt",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_ms"},
        tr_mod.run_retrain_round_job,
    )
    with t_store.get_sqlite_session() as s:
        mv2 = s.get(ModelVersion, "v2")
        assert mv2 is not None
        assert mv2.kind == "labels"

    unlink_spec = charts_router._build_linker_chart(t_store, mv2.settings_json, t_store.temp_dir, "unlinkables")
    tf_spec = charts_router._build_linker_chart(t_store, mv2.settings_json, t_store.temp_dir, "tf_adjustment")
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_fuse_wide_v_%' OR table_name LIKE '_labels_%'"
        ).fetchall()
    ]

    assert isinstance(cast("Any", unlink_spec), dict)
    assert any(k in unlink_spec for k in ("layer", "mark", "vconcat", "data", "datasets"))
    assert isinstance(cast("Any", tf_spec), dict)
    assert any(k in tf_spec for k in ("layer", "mark", "vconcat", "data", "datasets"))
    assert leaked == []


def test_unaligned_multisource_predict_full_and_pool_rescore(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_predict_job (mode='full' and fast-rescore mode='pool') aligns unaligned multi-source tables via widened views."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_left (unique_id INT, fn VARCHAR, sn VARCHAR, vec DOUBLE[3], only_l DATE); "
        "INSERT INTO src_left VALUES (1, 'Alice', 'Smith', [1.0, 2.0, 3.0], DATE '2020-01-01'), (2, 'Bob', 'Jones', [4.0, 5.0, 6.0], NULL); "
        "CREATE TABLE src_right (sn VARCHAR, unique_id VARCHAR, fn VARCHAR, vec DOUBLE[4], only_r INT); "
        "INSERT INTO src_right VALUES ('Smith', 'r1', 'Alice', [1.0, 2.0, 3.0, 4.0], 7), ('Jones', 'r2', 'Bobby', [1.0, 2.0, 3.0, 4.0], 8);"
    )
    vec_cmp = cast(
        "dict[str, Any]", cast("Any", cl.ArrayIntersectAtSizes("vec", [2]).get_comparison("duckdb")).as_dict()
    )
    rules = ["l.sn = r.sn", "l.fn = r.fn"]
    cmps = [_exact("fn"), _exact("sn"), vec_cmp]
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "left"}, {"name": "right"}],
            "link_mode": "link_only",
            "blocking": rules,
            "comparisons": cmps,
            "seed": 42,
        }
    )
    s_json = {
        "link_type": "link_only",
        "probability_two_random_records_match": 0.25,
        "blocking_rules_to_generate_predictions": rules,
        "comparisons": cmps,
    }
    with t_store.get_sqlite_session() as s:
        s.add_all(
            [
                ModelVersion(version="v1", kind="em", applied=True, threshold_weight=0.0, settings_json=s_json),
                ModelVersion(
                    version="v2",
                    parent_version="v1",
                    kind="labels",
                    applied=False,
                    threshold_weight=0.0,
                    settings_json=s_json,
                ),
            ]
        )
        s.commit()

    _run_job(
        t_store,
        "j_pred_full",
        "score_full",
        {"mode": "full", "model_version": "v1", "num_chunks": 1, "threshold": 0.0, "score_floor": -15.0},
        pred_mod.run_predict_job,
    )
    full_cnt = con.execute(
        "SELECT COUNT(*), COUNT(*) FILTER (WHERE source_dataset_l = source_dataset_r) FROM scored_pairs"
    ).fetchone()

    monkeypatch.setattr(pred_mod, "block_pairs_chunked", _raiser(AssertionError("block_pairs_chunked should not run")))
    monkeypatch.setattr(pred_mod, "score_pairs_chunked", _raiser(AssertionError("score_pairs_chunked should not run")))
    _run_job(
        t_store,
        "j_pred_pool",
        "score_pool",
        {"mode": "pool", "model_version": "v2", "pool_size": 100},
        pred_mod.run_predict_job,
    )

    bhash = pred_mod.compute_blocking_hash(con, {"left": "src_left", "right": "src_right"}, rules)
    pool_v2 = t_store.pairs_dir / bhash / "pool" / "review_pool_v2.parquet"
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_fuse_wide_v_%'"
        ).fetchall()
    ]

    assert full_cnt == (2, 0)
    assert pool_v2.is_file()
    assert pq.read_metadata(pool_v2).num_rows >= 1
    assert leaked == []


def test_distinct_source_uid_col_training_retrain_and_predict(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_training_job, run_retrain_round_job, and run_predict_job succeed when sources configure distinct unique_id_col names and mixed INT/VARCHAR PKs."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_left (left_pk INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_left VALUES (1, 'Alice', 'Smith'), (2, 'Bob', 'Jones'); "
        "CREATE TABLE src_right (right_pk VARCHAR, left_pk INT, fn VARCHAR, sn VARCHAR); "
        "INSERT INTO src_right VALUES ('r1', 99, 'Alice', 'Smith'), ('r2', 98, 'Alicia', 'Smith'), ('r3', 97, 'Bob', 'Jones');"
    )
    rules = ["l.sn = r.sn"]
    cmps = [_exact("sn"), _exact("fn")]
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "left", "unique_id_col": "left_pk"}, {"name": "right", "unique_id_col": "right_pk"}],
            "link_mode": "link_only",
            "deterministic_matching_rules": ["l.sn = r.sn AND l.fn = r.fn"],
            "blocking": rules,
            "comparisons": cmps,
            "seed": 42,
        }
    )

    _run_job(t_store, "j_du_tr", "train_em", {"kind": "em"})
    with t_store.get_sqlite_session() as s:
        mv1 = s.get(ModelVersion, "v1")
        assert mv1 is not None
        assert mv1.settings_json["unique_id_column_name"] == "left_pk"
        s.add(LabelSet(id="ls_du", name="DistinctUidLS", kind="human"))
        s.flush()
        s.add_all(
            [
                Label(
                    id="ldu1",
                    label_set_id="ls_du",
                    uid_l="1",
                    uid_r="r1",
                    src_l="left",
                    src_r="right",
                    clerical_match_score=1.0,
                    reviewer="e",
                    queue_source="al",
                ),
                Label(
                    id="ldu2",
                    label_set_id="ls_du",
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
        "j_du_rt",
        "train_retrain_round",
        {"kind": "retrain_round", "label_set_id": "ls_du"},
        tr_mod.run_retrain_round_job,
    )
    _run_job(
        t_store,
        "j_du_full",
        "score_full",
        {"mode": "full", "model_version": "v2", "num_chunks": 1, "threshold": -15.0, "score_floor": -15.0},
        pred_mod.run_predict_job,
    )

    scored_rows = con.execute(
        "SELECT left_pk_l, left_pk_r, source_dataset_l, source_dataset_r FROM scored_pairs ORDER BY left_pk_l, left_pk_r"
    ).fetchall()
    bhash = pred_mod.compute_blocking_hash(con, {"left": "src_left", "right": "src_right"}, rules)
    pool_v2 = t_store.pairs_dir / bhash / "pool" / "review_pool_v2.parquet"

    monkeypatch.setattr(pred_mod, "block_pairs_chunked", _raiser(AssertionError("block_pairs_chunked should not run")))
    monkeypatch.setattr(pred_mod, "score_pairs_chunked", _raiser(AssertionError("score_pairs_chunked should not run")))
    _run_job(
        t_store,
        "j_du_pool",
        "score_pool",
        {"mode": "pool", "model_version": "v1", "pool_size": 100},
        pred_mod.run_predict_job,
    )
    pool_v1 = t_store.pairs_dir / bhash / "pool" / "review_pool_v1.parquet"
    pool_rows = con.execute(
        "SELECT unique_id_l, unique_id_r FROM read_parquet(?) ORDER BY unique_id_l, unique_id_r", [pool_v1.as_posix()]
    ).fetchall()
    leaked = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_fuse_wide_v_%' OR table_name LIKE '_labels_%'"
        ).fetchall()
    ]

    assert pool_v2.is_file()
    assert pool_v1.is_file()
    assert ("1", "r1", "src_left", "src_right") in scored_rows or ("1", "r1", "left", "right") in scored_rows
    assert ("2", "r3") in {(r[0], r[1]) for r in scored_rows}
    assert ("1", "r1") in pool_rows
    assert ("2", "r3") in pool_rows
    assert leaked == []


def test_retrain_round_cancel_cleanup_uses_raw_con_for_labels_and_temp_views(
    t_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cancelled run_retrain_round_job passes raw_con to su.drop_rel and drop_temp_views so _labels_* and temp views do not leak."""
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ca (unique_id INT, fn VARCHAR, sn VARCHAR); INSERT INTO src_ca VALUES (1, 'Alice', 'Smith')"
    )
    con.execute(
        "CREATE TABLE src_cb (unique_id INT, fn VARCHAR, sn VARCHAR, extra VARCHAR); INSERT INTO src_cb VALUES (2, 'Alice', 'Smith', 'x')"
    )
    t_store.write_config(
        {
            **t_store.read_config(),
            "sources": [{"name": "src_ca"}, {"name": "src_cb"}],
            "link_mode": "link_only",
            "blocking": ["l.sn = r.sn"],
            "comparisons": [_exact("sn"), _exact("fn")],
        }
    )

    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_cancel_cln", name="CancelClean", kind="human"))
        s.flush()
        s.add(
            Label(
                id="lc_1",
                label_set_id="ls_cancel_cln",
                uid_l="1",
                uid_r="2",
                clerical_match_score=1.0,
                src_l="src_ca",
                src_r="src_cb",
                reviewer="e",
                queue_source="al",
            )
        )
        s.add(
            Job(
                id="j_rt_cancel_cln",
                kind="retrain_round",
                status="running",
                params_json={"kind": "retrain_round", "label_set_id": "ls_cancel_cln"},
            )
        )
        s.commit()

    seen_cons: list[tuple[str, Any]] = []
    orig_drop_rel = su.drop_rel
    orig_drop_views = drop_temp_views

    def _spy_drop_rel(c: Any, name: str | None) -> None:
        seen_cons.append(("drop_rel", c))
        orig_drop_rel(c, name)

    def _spy_drop_views(c: Any, views: Any) -> None:
        seen_cons.append(("drop_temp_views", c))
        orig_drop_views(c, views)

    monkeypatch.setattr(su, "drop_rel", _spy_drop_rel)
    monkeypatch.setattr(tr_mod, "drop_temp_views", _spy_drop_views)

    cancel_flag = threading.Event()
    ctx = JobContext(
        job_id="j_rt_cancel_cln",
        kind="retrain_round",
        params={"kind": "retrain_round", "label_set_id": "ls_cancel_cln"},
        store=t_store,
        cancel_flag=cancel_flag,
    )
    cursors: list[CancellableCursor] = []
    orig_get_cursor = ctx.get_duckdb_cursor

    def _track_cursor() -> Any:
        c = orig_get_cursor()
        cursors.append(c)
        return c

    monkeypatch.setattr(ctx, "get_duckdb_cursor", _track_cursor)

    def _cancel_in_em(*_a: Any, **_kw: Any) -> None:
        cancel_flag.set()
        raise JobCancelledException("cancelled during estimate_m")

    monkeypatch.setattr(tr_mod, "estimate_m_from_pairwise_labels", _cancel_in_em)

    with pytest.raises(JobCancelledException, match="cancelled during estimate_m"):
        tr_mod.run_retrain_round_job(ctx)

    assert len(cursors) == 1
    assert [op for op, _ in seen_cons] == ["drop_rel", "drop_temp_views"]
    assert all(not isinstance(c, CancellableCursor) and c is cursors[0]._raw for _, c in seen_cons)
    leftover = [
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%' OR table_name LIKE '_labels_%' OR table_name LIKE '_fuse_wide_v_%'"
        ).fetchall()
    ]
    assert leftover == []
    with pytest.raises(duckdb.ConnectionException):
        cursors[0]._raw.execute("SELECT 1")


def test_tool_page_candidate_ordering_and_missing_source_cols(t_store: ProjectStore) -> None:
    """Verify candidate ordering uses match_weight DESC then id_l/id_r/sl/sr ASC and handles missing source_dataset cols."""
    con = t_store.get_duckdb_connection()
    t_store.write_config(
        {
            **t_store.read_config(),
            "link_mode": "link_and_dedupe",
            "sources": [{"name": "s0"}, {"name": "s1"}, {"name": "s2"}],
            "comparisons": [_exact("fn")],
        }
    )
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)"
    )
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)",
        [
            ("s1", "a1", "s2", "a", 1.0),
            ("s1", "a1", "s2", "c", 5.0),
            ("s1", "a1", "s0", "c", 5.0),
            ("s2", "a", "s1", "a1", 5.0),
            ("s0", "a", "s1", "a1", 5.0),
            ("s1", "a1", "s2", "z", 9.0),
        ],
    )
    set_active_store(t_store)
    try:
        tk1 = issue_tool_ticket(record_id="s1:a1", scores_visible=True, queue_source="bridge")
        html1 = bytes(get_tool_page(tk1.ticket_id, scores_visible=True, store=t_store).body).decode("utf-8")
        m1 = re.search(r"window\.pairwise_comparison_data_from_splink = (\[[\s\S]*?\]);", html1)
        assert m1 is not None
        pairs1 = [
            (r["source_dataset_l"], r["unique_id_l"], r["source_dataset_r"], r["unique_id_r"])
            for r in json.loads(m1.group(1))
            if r["unique_id_l"] != r["unique_id_r"]
        ]
        assert pairs1 == [
            ("s2", "z", "s1", "a1"),
            ("s0", "a", "s1", "a1"),
            ("s2", "a", "s1", "a1"),
            ("s0", "c", "s1", "a1"),
            ("s2", "c", "s1", "a1"),
            ("s2", "a", "s1", "a1"),
        ]

        con.execute("DROP TABLE scored_pairs")
        con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?)", [("a1", "a", 1.0), ("a1", "z", 9.0)])
        t_store.write_config({**t_store.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "s1"}]})

        tk2 = issue_tool_ticket(record_id="a1", scores_visible=True, queue_source="bridge")
        html2 = bytes(get_tool_page(tk2.ticket_id, scores_visible=True, store=t_store).body).decode("utf-8")
        m2 = re.search(r"window\.pairwise_comparison_data_from_splink = (\[[\s\S]*?\]);", html2)
        assert m2 is not None
        pairs2 = [
            (r["unique_id_l"], r["unique_id_r"])
            for r in json.loads(m2.group(1))
            if r["unique_id_l"] != r["unique_id_r"]
        ]
        assert pairs2 == [("z", "a1"), ("a", "a1")]
    finally:
        set_active_store(None)
