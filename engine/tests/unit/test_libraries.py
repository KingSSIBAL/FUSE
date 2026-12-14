"""Unit tests for SynonymStore overlay, seeding, CSV import/export, RE2 replacement, and path validation."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import pytest
from sqlalchemy import select

import fused_engine.libraries as lib_mod
from fused_engine.api.routers.libraries import export_library_csv
from fused_engine.errors import FuseProblemError
from fused_engine.ingest import _validate_source_file
from fused_engine.libraries import SynonymStore, compile_nfkc_sql, compile_synonym_replace_sql
from fused_engine.sqlutil import register_sql_macros
from fused_engine.storage.database import create_session_factory, create_sqlite_engine, init_db
from fused_engine.storage.models import Synonym, _uuid7_str
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from collections.abc import Callable, Generator


@pytest.fixture
def lib_con() -> Generator[duckdb.DuckDBPyConnection, None, None]:
    con = duckdb.connect(":memory:")
    register_sql_macros(con)
    try:
        yield con
    finally:
        con.close()


def test_synonym_store_overlay_import_csv_and_re2_replacer(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify SynonymStore global/project tier overlay, seeding, import_csv, and RE2 word-boundary replacement."""
    st = SynonymStore(temp_project_store)
    st.create_synonym("company_suffixes", "corp", "Corporation", ["corp.", "corp"], scope="global")
    assert st.get_canonical_mapping("company_suffixes")["corp."] == "Corporation"

    proj_syn = st.create_synonym("company_suffixes", "corp", "Corporate Division", ["corp.", "corp"], scope="project")
    assert st.get_canonical_mapping("company_suffixes")["corp."] == "Corporate Division"
    assert st.list_synonyms(category="company_suffixes", search="corporation") == ([], 0)
    matched_proj, total_proj = st.list_synonyms(category="company_suffixes", search="corporate division")
    assert total_proj == 1
    assert matched_proj[0].canonical == "Corporate Division"
    assert st.list_synonyms(category="company_suffixes", scope="global", search="corporation")[1] == 1
    assert st.delete_synonym(proj_syn.id) is True

    st.seed_default_libraries()
    assert {"company_suffixes", "address_terms", "person_names"}.issubset(st.get_categories())

    csv_in = tmp_path / "synonyms.csv"
    csv_in.write_text("Term,Canonical\nCORP_X,Corporation X\n", encoding="utf-8")
    assert st.import_csv(csv_in, category="company_suffixes") == 1
    assert st.get_canonical_mapping("company_suffixes").get("corp_x") == "Corporation X"

    con = duckdb.connect(":memory:")
    try:
        mp = {"corp.": "Corporation", "corp": "Corporation", "inc.": "Incorporated", "llc": "Limited Liability Company"}
        expr = compile_synonym_replace_sql("raw_val", mp)
        for raw_in, expected in (
            ("Acme Corp.", "Acme Corporation"),
            ("Corpus Christi Inc.", "Corpus Christi Incorporated"),
            ("Alpha LLC", "Alpha Limited Liability Company"),
        ):
            assert con.execute(f"SELECT {expr} FROM (SELECT '{raw_in}' AS raw_val)").fetchone() == (expected,)

        for cat, raw_in, expected in (
            ("person_names", "José", "José"),
            ("person_names", "Jos Smith", "Joseph Smith"),
            ("address_terms", "5 Allée", "5 Allée"),
            ("address_terms", "5 E Main", "5 East Main"),
            ("address_terms", "123 Main St., Apt. 4", "123 Main Street, Apartment 4"),
            ("company_suffixes", "Déco", "Déco"),
            ("company_suffixes", "Acme Co", "Acme Company"),
            ("company_suffixes", "Acme Corp., USA", "Acme Corporation, USA"),
            ("company_suffixes", "Acme L.L.C., USA", "Acme Limited Liability Company, USA"),
            ("company_suffixes", "Acme (Corp.)", "Acme (Corporation)"),
        ):
            seed_expr = compile_synonym_replace_sql("raw_val", st.get_canonical_mapping(cat))
            assert con.execute(f"SELECT {seed_expr} FROM (SELECT ? AS raw_val)", [raw_in]).fetchone() == (expected,)
    finally:
        con.close()


def test_synonym_store_category_pushdown_and_null_variants(temp_project_store: ProjectStore) -> None:
    """Verify SynonymStore pushes category into SQL query and safely coalesces NULL variants_json."""
    st = SynonymStore(temp_project_store)
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            Synonym(
                id=_uuid7_str(),
                category="custom_cat",
                term="null_var",
                canonical="Null Var Canon",
                variants_json=None,
                scope="project",
            )
        )
        s.add(
            Synonym(
                id=_uuid7_str(),
                category="other_cat",
                term="other_term",
                canonical="Other Canon",
                variants_json=["other"],
                scope="project",
            )
        )
        s.commit()

    mapping = st.get_canonical_mapping("custom_cat")
    assert "null_var" in mapping
    assert mapping["null_var"] == "Null Var Canon"
    assert "other_term" not in mapping


def test_synonym_self_canonical_override_suppresses_global(temp_project_store: ProjectStore) -> None:
    """Verify project self-canonical override suppresses global synonym mapping."""
    st = SynonymStore(temp_project_store)
    st.create_synonym("company_suffixes", "corp", "Corporation", ["corp"], scope="global")
    assert st.get_canonical_mapping("company_suffixes").get("corp") == "Corporation"

    st.create_synonym("company_suffixes", "corp", "Corp", ["corp"], scope="project")
    assert "corp" not in st.get_canonical_mapping("company_suffixes")


def test_eng_api_02_export_library_csv_null_byte_validation(temp_project_store: ProjectStore) -> None:
    """Verify ENG-API-02: export_library_csv rejects null byte in destination_path with 400 instead of 500."""
    with pytest.raises(FuseProblemError) as exc_info:
        export_library_csv(destination_path="output\0bad.csv", store=temp_project_store)

    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "INVALID_EXPORT_PATH"


def test_export_library_csv_no_truncation_and_streaming(temp_project_store: ProjectStore) -> None:
    """Verify export_library_csv writes destination file and streams CSV when destination_path is None."""
    st = SynonymStore(temp_project_store)
    for i in range(10):
        st.create_synonym("export_test", f"term_{i}", f"Canonical_{i}", [f"var_{i}"], scope="project")

    items, total = st.list_synonyms(category="export_test", limit=None)
    assert len(items) == 10
    assert total == 10

    out_file = temp_project_store.project_dir / "exports" / "exported.csv"
    resp = export_library_csv(category="export_test", destination_path=str(out_file), store=temp_project_store)
    assert resp.status_code == 200
    export_info = json.loads(bytes(resp.body))
    dest_path = Path(export_info["path"])
    assert dest_path.exists()
    content = dest_path.read_text(encoding="utf-8")
    assert "term_0" in content
    assert "term_9" in content

    resp_stream = export_library_csv(category="export_test", destination_path=None, store=temp_project_store)
    assert resp_stream.status_code == 200
    assert resp_stream.media_type == "text/csv"
    stream_content = bytes(resp_stream.body).decode("utf-8")
    assert "term_0" in stream_content
    assert "term_9" in stream_content


def test_lib_02_list_synonyms_search_by_variant(temp_project_store: ProjectStore) -> None:
    """Verify LIB-02: SynonymStore.list_synonyms search matches terms inside variants_json."""
    st = SynonymStore(temp_project_store)
    st.create_synonym("company_suffixes", "co", "Company", ["company", "co.", "cie"], scope="project")

    items, count = st.list_synonyms(category="company_suffixes", search="cie")
    assert count >= 1
    assert any(item.term == "co" and "cie" in (item.variants_json or []) for item in items)

    items_none, count_none = st.list_synonyms(category="company_suffixes", search="completely_unknown_variant_xyz")
    assert count_none == 0
    assert len(items_none) == 0


def test_lib_03_export_library_to_csv_unconstrained_export(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify LIB-03: export_library_to_csv aligns unconstrained_export parameter between router and service."""
    st = SynonymStore(temp_project_store)
    for i in range(60):
        st.create_synonym("large_cat", f"term_{i}", f"Canon_{i}", scope="project")

    csv_limited = st.export_library_to_csv(category="large_cat", unconstrained_export=False, limit=10)
    assert isinstance(csv_limited, str)
    lines_limited = [line for line in csv_limited.strip().split("\n") if line]
    assert len(lines_limited) == 11

    csv_all = st.export_library_to_csv(category="large_cat", unconstrained_export=True)
    assert isinstance(csv_all, str)
    lines_all = [line for line in csv_all.strip().split("\n") if line]
    assert len(lines_all) == 61

    out_file = tmp_path / "lib_export.csv"
    res_path = st.export_library_to_csv(destination_path=out_file, category="large_cat", unconstrained_export=True)
    assert Path(res_path).exists()
    file_content = Path(res_path).read_text(encoding="utf-8")
    assert "term_0" in file_content
    assert "term_59" in file_content


def test_lib_04_duplicate_synonym_on_conflict_do_update(
    temp_project_store: ProjectStore, lib_con: duckdb.DuckDBPyConnection
) -> None:
    """Verify SynonymStore.create_synonym atomically updates on conflict and shields shorter global seeds + NFKC."""
    st = SynonymStore(temp_project_store)

    syn1 = st.create_synonym("conflict_cat", "dup_term", "First Canon", ["v1"], scope="project")
    assert syn1.canonical == "First Canon"

    syn2 = st.create_synonym("conflict_cat", "dup_term", "Second Canon", ["v2"], scope="project")
    assert syn2.id == syn1.id
    assert syn2.canonical == "Second Canon"
    assert syn2.variants_json == ["v2"]

    syn3 = st.create_synonym("conflict_cat", "dup_term", "Third Canon", ["v3"], scope="project")
    assert syn3.id == syn1.id
    assert syn3.canonical == "Third Canon"
    assert syn3.variants_json == ["v3"]

    st.seed_default_libraries()
    st.create_synonym("company_suffixes", "limited", "Ltd", ["limited"], scope="project")
    st.create_synonym("company_suffixes", "corporation", "Corp", ["corporation"], scope="project")
    mp = st.get_canonical_mapping("company_suffixes")
    sql_expr = compile_synonym_replace_sql("raw_co", mp, chunk_size=2)
    for raw_co, exp_co in (
        ("Acme Limited", "Acme Ltd"),
        ("Acme Ltd", "Acme Ltd"),
        ("Acme \uff2c\uff49\uff4d\uff49\uff54\uff45\uff44", "Acme Ltd"),
        ("Globex Corporation", "Globex Corp"),
        ("Globex \uff23\uff4f\uff52\uff50\uff4f\uff52\uff41\uff54\uff49\uff4f\uff4e", "Globex Corp"),
    ):
        assert lib_con.execute(f"SELECT {sql_expr} FROM (SELECT ? AS raw_co)", [raw_co]).fetchone() == (exp_co,)

    direct_sql = compile_synonym_replace_sql("raw_co", {"limited": "Ltd", "ltd": "Limited", "0": "Zero"}, chunk_size=1)
    assert lib_con.execute(f"SELECT {direct_sql} FROM (SELECT 'Acme Limited 0' AS raw_co)").fetchone() == (
        "Acme Ltd Zero",
    )


def test_lib_05_synonym_diacritics_nfkc_casefold_matching(
    temp_project_store: ProjectStore, lib_con: duckdb.DuckDBPyConnection
) -> None:
    """Verify LIB-05: Case-insensitive synonym match applies NFKC and casefolding for accented terms."""
    st = SynonymStore(temp_project_store)
    st.create_synonym("accent_cat", "café", "Coffee Shop", ["cafeteria"], scope="project")
    st.create_synonym("accent_cat", "société", "Company", ["cie"], scope="project")

    items_decomp, count_decomp = st.list_synonyms(category="accent_cat", search="cafe\u0301")
    assert count_decomp >= 1
    assert any(item.term == "café" for item in items_decomp)

    items_upper, count_upper = st.list_synonyms(category="accent_cat", search="CAFÉ")
    assert count_upper >= 1
    assert any(item.term == "café" for item in items_upper)

    mapping = st.get_canonical_mapping("accent_cat")
    assert mapping.get("café") == "Coffee Shop"

    sql_expr = compile_synonym_replace_sql("raw_name", mapping)
    assert lib_con.execute(f"SELECT {sql_expr} FROM (SELECT 'Le Café Central' AS raw_name)").fetchone() == (
        "Le Coffee Shop Central",
    )
    assert lib_con.execute(f"SELECT {sql_expr} FROM (SELECT 'Le Cafe\u0301 Central' AS raw_name)").fetchone() == (
        "Le Coffee Shop Central",
    )


def test_lib_export_win_dev_name_and_empty_dest_validation(temp_project_store: ProjectStore) -> None:
    """Verify export_library_to_csv rejects reserved Windows device names, invalid chars, and empty destination paths."""
    st = SynonymStore(temp_project_store)
    st.create_synonym("company_suffixes", "inc", "Incorporated", scope="project")

    for reserved_name in ("CON.csv", "nul", "COM1", "PRN.txt", "AUX.csv", "LPT2"):
        with pytest.raises(FuseProblemError) as exc_info:
            st.export_library_to_csv(destination_path=reserved_name)
        assert exc_info.value.status_code == 400
        assert exc_info.value.code == "INVALID_EXPORT_PATH"
        assert "Reserved Windows device name is not allowed" in exc_info.value.detail

    for bad_os_dest in ("bad*name?.csv", "bad|name<>.csv", temp_project_store.project_dir / "bad*dir" / "out.csv"):
        with pytest.raises(FuseProblemError) as exc_info:
            st.export_library_to_csv(destination_path=bad_os_dest)
        assert exc_info.value.status_code == 400
        assert exc_info.value.code == "INVALID_EXPORT_PATH"

    for empty_path in ("", "   ", "\t", "\n", "  \t\n "):
        with pytest.raises(FuseProblemError) as exc_info:
            st.export_library_to_csv(destination_path=empty_path)
        assert exc_info.value.status_code == 400
        assert exc_info.value.code == "INVALID_EXPORT_PATH"
        assert exc_info.value.detail == "Destination path cannot be empty."
        assert exc_info.value.remediation == "Provide a valid destination path ending in .csv."


def test_lib_import_transient_dup_drop(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify LIB-IMPORT-TRANSIENT-DUP-DROP: Duplicate rows within the same CSV update the tracked Synonym instance."""
    st = SynonymStore(temp_project_store)
    csv_file = tmp_path / "intra_dup.csv"
    csv_file.write_text(
        'category,term,canonical,variants\ncompany_suffixes,acme,Acme Initial,acme\ncompany_suffixes,acme,Acme Updated,"acme,acme corp"\n',
        encoding="utf-8",
    )

    assert st.import_csv(csv_file) == 2

    mapping = st.get_canonical_mapping("company_suffixes")
    assert mapping.get("acme") == "Acme Updated"
    assert mapping.get("acme corp") == "Acme Updated"

    with temp_project_store.get_sqlite_session() as s:
        records = s.scalars(select(Synonym).where(Synonym.category == "company_suffixes", Synonym.term == "acme")).all()
        assert len(records) == 1
        assert records[0].canonical == "Acme Updated"
        assert records[0].variants_json == ["acme", "acme corp"]


def test_synonym_global_store_cache_dispose_and_noncsv_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cached/disposed :memory: global engine in pytest and .csv export suffix guard."""
    monkeypatch.delenv("FUSED_DATA_DIR", raising=False)
    st_mem = ProjectStore(tmp_path / "proj_mem")
    st_mem.initialize_layout("Mem Global")
    disposed = False
    try:
        s1 = SynonymStore(st_mem)
        s1.create_synonym("global_cat", "gterm", "Global Canon", scope="global")
        s2 = SynonymStore(st_mem)
        assert s1.global_session_factory is s2.global_session_factory
        assert s2.get_canonical_mapping("global_cat").get("gterm") == "Global Canon"
        engines = getattr(st_mem, "_test_global_engines", [])
        assert len(engines) == 1
        orig_dispose = engines[0].dispose

        def _spy_dispose() -> None:
            nonlocal disposed
            disposed = True
            orig_dispose()

        monkeypatch.setattr(engines[0], "dispose", _spy_dispose)

        st_mem.yaml_path.write_text("name: sentinel\n", encoding="utf-8")
        yaml_before = st_mem.yaml_path.read_text(encoding="utf-8")
        for bad_dest in (st_mem.yaml_path, "notes.txt", "no_ext"):
            with pytest.raises(FuseProblemError) as exc_info:
                s2.export_library_to_csv(destination_path=bad_dest)
            assert exc_info.value.status_code == 400
            assert exc_info.value.code == "INVALID_EXPORT_PATH"
        assert st_mem.yaml_path.read_text(encoding="utf-8") == yaml_before
    finally:
        st_mem.close()
    assert disposed is True


def test_synonym_global_store_fused_data_dir_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FUSED_DATA_DIR takes priority over APPDATA outside PYTEST_CURRENT_TEST."""
    data_dir = tmp_path / "fused_data"
    fake_appdata = tmp_path / "appdata"
    monkeypatch.setenv("FUSED_DATA_DIR", str(data_dir))
    monkeypatch.setenv("APPDATA", str(fake_appdata))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    orig_g_fac = lib_mod._G_FAC
    lib_mod._G_FAC = None
    st_disk = ProjectStore(tmp_path / "proj_disk")
    st_disk.initialize_layout("Disk Global")
    try:
        SynonymStore(st_disk).create_synonym("disk_cat", "dterm", "Disk Canon", scope="global")
        assert (data_dir / "global_libraries.sqlite").is_file()
        assert not (fake_appdata / "FUSE" / "global_libraries.sqlite").exists()
    finally:
        if lib_mod._G_FAC is not None:
            lib_mod._G_FAC.kw["bind"].dispose()
        lib_mod._G_FAC = orig_g_fac
        st_disk.close()


def test_compile_synonym_replace_adjacent_nonascii_and_category_pushdown(
    temp_project_store: ProjectStore, lib_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify adjacent non-ASCII synonym replacement, no self-expansion, and list_synonyms category pushdown."""
    expr = compile_synonym_replace_sql("raw_val", {"café": "Coffee"})
    assert lib_con.execute(f"SELECT {expr} FROM (SELECT 'Café Café' AS raw_val)").fetchone() == ("Coffee Coffee",)
    assert lib_con.execute(f"SELECT {expr} FROM (SELECT 'Café Café Café' AS raw_val)").fetchone() == (
        "Coffee Coffee Coffee",
    )

    for mp, raw_in, expected in (
        ({"café": "1st Café"}, "the café place", "the 1st Café place"),
        ({"café": "1st Café"}, "Café Café", "1st Café 1st Café"),
        ({"café": "O'Brien \\1 Café"}, "the café place", "the O'Brien \\1 Café place"),
    ):
        self_expr = compile_synonym_replace_sql("raw_val", mp)
        assert lib_con.execute(f"SELECT {self_expr} FROM (SELECT ? AS raw_val)", [raw_in]).fetchone() == (expected,)

    st = SynonymStore(temp_project_store)
    seen_k: list[str] = []
    orig_all = st._all

    def _spy_all(*scs: str, k: str = "") -> Any:
        seen_k.append(k)
        return orig_all(*scs, k=k)

    monkeypatch.setattr(st, "_all", _spy_all)
    items, total = st.list_synonyms(category="company_suffixes", limit=50)
    assert seen_k == ["company_suffixes"]
    assert total > 0
    assert items
    assert all(i.category == "company_suffixes" for i in items)


@pytest.mark.parametrize(
    ("bad_input", "expected_code"),
    [
        ("", "INVALID_FILE_PATH"),
        ("bad\0file.csv", "PATH_TRAVERSAL_DETECTED"),
        ("CON.csv", "INVALID_FILE_PATH"),
        ("NUL", "INVALID_FILE_PATH"),
        ("__DIR__", "INVALID_FILE_TYPE"),
        ("__MISSING__", "FILE_NOT_FOUND"),
    ],
)
def test_validate_local_file_path_and_bom_csv_imports(
    temp_project_store: ProjectStore, tmp_path: Path, bad_input: str, expected_code: str
) -> None:
    """Verify shared file path validation (null bytes, reserved device names, directories) and BOM CSV imports."""
    target = (
        str(tmp_path)
        if bad_input == "__DIR__"
        else (str(tmp_path / "missing.csv") if bad_input == "__MISSING__" else bad_input)
    )
    st = SynonymStore(temp_project_store)
    validators: tuple[Callable[[], object], ...] = (
        lambda: _validate_source_file(target),
        lambda: st.import_csv(target),
    )

    for fn in validators:
        with pytest.raises(FuseProblemError) as exc_info:
            fn()
        assert exc_info.value.status_code == 400
        assert exc_info.value.code == expected_code

    for name, bom, enc in (
        ("u8.csv", b"\xef\xbb\xbf", "utf-8"),
        ("u16le.csv", b"\xff\xfe", "utf-16-le"),
        ("u16be.csv", b"\xfe\xff", "utf-16-be"),
    ):
        p = tmp_path / name
        p.write_bytes(bom + f"term,canonical\n{name.split('.')[0]},Canon_{enc}\n".encode(enc))
        assert st.import_csv(p, category="bom_cat") == 1
    mp = st.get_canonical_mapping("bom_cat")
    assert (mp["u8"], mp["u16le"], mp["u16be"]) == ("Canon_utf-8", "Canon_utf-16-le", "Canon_utf-16-be")


def test_export_library_csv_fresh_category_filter_and_last_export_count(temp_project_store: ProjectStore) -> None:
    """Verify category-filtered export seeds defaults on a fresh store and reports last_export_count."""
    st = SynonymStore(temp_project_store)

    csv_cat = st.export_library_to_csv(category="company_suffixes")
    cat_count = st.last_export_count
    fresh_nonexistent = st.export_library_to_csv(category="unseeded_cat")

    assert isinstance(csv_cat, str)
    assert cat_count > 0
    assert cat_count == len(csv_cat.strip().splitlines()) - 1
    assert st.last_export_count == 0
    assert isinstance(fresh_nonexistent, str)
    assert len(fresh_nonexistent.strip().splitlines()) == 1


def test_synonym_chr1_preservation_seed_lock_retry_and_given_names_alias(
    temp_project_store: ProjectStore,
    lib_con: duckdb.DuckDBPyConnection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify chr(1) control characters survive synonym_replace, given_names matches person_names, and seed_default_libraries retries DB locks."""
    expr = compile_synonym_replace_sql("raw_val", {"corp": "Corporation", "inc": "Incorporated"})
    st = SynonymStore(temp_project_store)
    seed_dir = tmp_path / "res" / "libraries" / "seed"
    seed_dir.mkdir(parents=True)
    (seed_dir / "company_legal_forms.csv").write_text(
        "term,canonical,variants\ncorp,Corporation,corp.\n", encoding="utf-8"
    )
    eng = create_sqlite_engine(":memory:")
    init_db(eng)
    raw_fac = create_session_factory(eng)
    attempts = 0

    @contextmanager
    def _flaky_global_fac() -> Generator[Any, None, None]:
        nonlocal attempts
        attempts += 1
        with raw_fac() as sess:
            orig_exec = sess.execute
            if attempts == 1:
                monkeypatch.setattr(
                    sess,
                    "execute",
                    lambda *_a, **_kw: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
                )
            else:
                monkeypatch.setattr(sess, "execute", orig_exec)
            yield sess

    chr1_results = [
        lib_con.execute(f"SELECT {expr} FROM (SELECT ? AS raw_val)", [v]).fetchone()
        for v in ("alpha\x01beta", "\x01", "x\x010y\x011z\x01\x02\x03", "\x01corp\x01")
    ]
    gn_items, gn_total = st.list_synonyms(category="given_names", limit=None)
    pn_items, pn_total = st.list_synonyms(category="person_names", limit=None)
    monkeypatch.setattr("fused_engine.storage.database.time.sleep", lambda _d: None)
    monkeypatch.setattr("fused_engine.libraries.resolve_resources_dir", lambda: tmp_path / "res")
    st_retry = SynonymStore(temp_project_store, global_session_factory=_flaky_global_fac)
    try:
        st_retry.seed_default_libraries()
        seed_attempts = attempts
        seeded_map = st_retry.get_canonical_mapping("company_suffixes")
    finally:
        eng.dispose()

    assert chr1_results == [("alpha\x01beta",), ("\x01",), ("x\x010y\x011z\x01\x02\x03",), ("\x01Corporation\x01",)]
    assert gn_total > 0
    assert gn_total == pn_total
    assert [e.id for e in gn_items] == [e.id for e in pn_items]
    assert seed_attempts == 2
    assert seeded_map.get("corp") == "Corporation"
    assert seeded_map.get("corp.") == "Corporation"


def test_synonym_replace_full_uax15_nfkc_compat_chars_via_preview(temp_project_store: ProjectStore) -> None:
    """Verify full UAX #15 NFKC compatibility chars (™, №, Ⅱ, ², ①) match stored synonyms in preview_macro_transformations."""
    from fused_engine.normalize import preview_macro_transformations
    from fused_engine.schemas import MacroDefinition, MacroStep

    st = SynonymStore(temp_project_store)
    for term, canon in (("tm", "Trademark"), ("no", "Number"), ("ii", "Second"), ("2", "Two"), ("1", "One")):
        st.create_synonym("nfkc_compat", term, canon, scope="project")
    m = MacroDefinition(
        id="m_nfkc_syn",
        name="CompatSyn",
        input_column="v",
        output_column="vo",
        steps=[MacroStep(type="synonym_replace", params={"category": "nfkc_compat"})],
    )
    res = preview_macro_transformations(
        m, ["Acme \u2122", "\u2116 5", "Henry \u2161", "item \u00b2", "rank \u2460", None], synonym_store=st
    )
    assert res.output_values == ["Acme Trademark", "Number 5", "Henry Second", "item Two", "rank One", None]


def test_libraries_eszett_given_names_global_canonical_preservation_and_owasp_csv(
    temp_project_store: ProjectStore, lib_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify T3-03 (German Eszett), T3-07 (given_names listing), P2-A3-01 (global group preserved), M-01 (LF + scope OWASP formula escaping), and H-01 (exports/ confinement)."""
    import csv
    import io

    st = SynonymStore(temp_project_store)
    st.create_synonym("address_terms", "straße", "strasse", scope="project")
    addr_map = st.get_canonical_mapping("address_terms")
    assert addr_map.get("straße") == "strasse"
    sql_expr = compile_synonym_replace_sql("col", addr_map)
    assert lib_con.execute(f"SELECT {sql_expr} FROM (SELECT 'Haupt Straße 5' AS col)").fetchone() == (
        "Haupt strasse 5",
    )

    st.create_synonym("given_names", "al", "Alexander", variants=["alex"], scope="project")
    gn_rows, _ = st.list_synonyms(category="given_names", scope="project")
    assert any(r.term == "al" and r.canonical == "Alexander" for r in gn_rows)

    st.seed_default_libraries()
    st.create_synonym("person_names", "robby_custom", "Robert", scope="project")
    pn_map = st.get_canonical_mapping("person_names")
    assert pn_map.get("robby_custom") == "Robert"
    assert pn_map.get("bob") == "Robert"

    payloads = ("=CMD|' /C calc'!A0", "+SUM(1,2)", "-2+3", "@SUM(A1)", "\t=1+1", "\n=1+1", "\r=1+1", "  =1+1", " +99")
    for idx, payload in enumerate(payloads):
        st.create_synonym(f"=cat_{idx}", f"term_{idx}", payload, scope="project")
    st.create_synonym("owasp_terms", "  @mal_term", "SafeCanon", scope="project")
    assert lib_mod._sanitize_formula("\n=scope_cmd") == "'\n=scope_cmd"

    out_csv = tmp_path / "safe_export.csv"
    temp_project_store.project_dir.mkdir(parents=True, exist_ok=True)
    exported_text = st.export_library_to_csv(category=None)
    assert isinstance(exported_text, str)
    parsed_rows = list(csv.DictReader(io.StringIO(exported_text)))
    owasp_rows = [r for r in parsed_rows if r["category"].startswith("'=cat_") or r["category"] == "owasp_terms"]
    assert len(owasp_rows) == len(payloads) + 1
    for r in owasp_rows:
        for field_name in ("category", "term", "canonical", "scope"):
            val = r[field_name]
            assert not val.startswith(("=", "+", "-", "@", "\t", "\n", "\r"))
            assert not val.lstrip().startswith(("=", "+", "-", "@"))

    with pytest.raises(FuseProblemError) as exc_inproj:
        st.export_library_to_csv(destination_path=temp_project_store.project_dir / "lib_atomic.csv")
    assert (exc_inproj.value.status_code, exc_inproj.value.code) == (400, "INVALID_EXPORT_PATH")

    proj_csv = temp_project_store.project_dir / "exports" / "lib_atomic.csv"
    res_path = st.export_library_to_csv(destination_path=proj_csv)
    assert res_path == proj_csv.resolve()
    assert proj_csv.is_file()
    assert not list(proj_csv.parent.glob(".lib_atomic.csv.*.tmp"))

    ext_res = st.export_library_to_csv(destination_path=out_csv)
    assert ext_res == out_csv.resolve()
    assert out_csv.is_file()


def test_f056_import_csv_enforces_extension_allowlist_and_vt_ff_formula_sanitization(
    temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify F-056: SynonymStore.import_csv rejects non-CSV/TSV/TAB extensions with 400 UNSUPPORTED_FORMAT and accepts .csv/.tsv/.tab."""
    st = SynonymStore(temp_project_store)
    for bad_name in ("secrets.conf", "config.ini", "data.json", "notes.txt", "dump.parquet", "no_ext"):
        bad_file = tmp_path / bad_name
        bad_file.write_text("term,canonical\nfoo,Bar\n", encoding="utf-8")
        with pytest.raises(FuseProblemError) as exc_info:
            st.import_csv(bad_file, category="leak")
        assert exc_info.value.status_code == 400
        assert exc_info.value.code == "UNSUPPORTED_FORMAT"

    for ok_name in ("upper.CSV", "syns.tsv", "syns.tab"):
        ok_file = tmp_path / ok_name
        ok_file.write_text("term,canonical\ncorp_ok,Corporation OK\n", encoding="utf-8")
        assert st.import_csv(ok_file, category="ext_ok") == 1

    # F-032: real tab-delimited .tsv and .tab files (including comma-containing variants) must import 100% of rows
    for tsv_name, term_key in (("real.tsv", "inc_tsv"), ("real.tab", "inc_tab")):
        tsv_file = tmp_path / tsv_name
        tsv_file.write_text(
            f"term\tcanonical\tvariants\n{term_key}\tIncorporated\t{term_key}.,corp\n", encoding="utf-8"
        )
        assert st.import_csv(tsv_file, category="tsv_cat") == 1
        mapping = st.get_canonical_mapping("tsv_cat")
        assert mapping[term_key] == "Incorporated"
        assert mapping["corp"] == "Incorporated"

    assert lib_mod._sanitize_formula("\x0b=CMD()") == "'\x0b=CMD()"
    assert lib_mod._sanitize_formula("\x0c+1") == "'\x0c+1"
    assert lib_mod._sanitize_formula("\u00a0=HYPERLINK()") == "'\u00a0=HYPERLINK()"
    assert lib_mod._sanitize_formula("\ufeff@SUM(1)") == "'\ufeff@SUM(1)"
    assert lib_mod._sanitize_formula(" \u200b=CMD()") == "' \u200b=CMD()"
    assert lib_mod._sanitize_formula("\u00a0\ufeff=CMD()") == "'\u00a0\ufeff=CMD()"
    assert lib_mod._sanitize_formula("\u00a0safe") == "\u00a0safe"


def test_nfkc_and_synonym_sql_boundary_cases(lib_con: duckdb.DuckDBPyConnection) -> None:
    """Verify fullwidth NFKC bounds, ligature expansion, placeholder encoding, sort order, and word boundaries."""
    nfkc_expr = compile_nfkc_sql("v")
    for raw_in, exp in (
        ("\uff5e", "~"),
        ("\uff5f", "\uff5f"),
        ("\u3000\u00a0", "  "),
        ("\ufb00\ufb01\ufb02\ufb03\ufb04\ufb05\ufb06", "fffiflffifflstst"),
    ):
        assert lib_con.execute(f"SELECT {nfkc_expr} FROM (SELECT ? AS v)", [raw_in]).fetchone() == (exp,)

    assert lib_mod._ph_sql(2) == "chr(1) || chr(18) || chr(3)"
    assert compile_synonym_replace_sql(input_expr="raw", mapping={"café": "café"}) == "CAST(raw AS VARCHAR)"

    ordered_sql = compile_synonym_replace_sql("raw", {"ab": "VERY_LONG_CANON", "abcd": "S"})
    assert lib_con.execute(f"SELECT {ordered_sql} FROM (SELECT 'abcd' AS raw)").fetchone() == ("S",)

    chunk1_sql = compile_synonym_replace_sql("raw", {"aa": "A", "bb": "B"}, chunk_size=1)
    assert chunk1_sql.count("FROM (SELECT") == 4
    chunk0_sql = compile_synonym_replace_sql("raw", {"aa": "A"}, chunk_size=0)
    assert lib_con.execute(f"SELECT {chunk0_sql} FROM (SELECT 'aa' AS raw)").fetchone() == ("A",)

    boundary_map = {
        "".join(["_", "tag"]): "TAG",
        "-a": "DASH",
        "~a": "TILDE",
        "!a!": "BANG",
        "_!": "UBANG",
        "!x_": "BUND",
        "!a_!": "BUND2",
        "!a-": "BDASH",
        "!a~": "BTILDE",
    }
    b_sql = compile_synonym_replace_sql("raw", boundary_map)
    for raw_in, exp in (
        (",_tag,", ",TAG,"),
        (",-a ", ",-a "),
        (",~a ", ",~a "),
        (",!a! ", ",!a! "),
        (",_! ", ",UBANG "),
        (" !x_,", " BUND,"),
        (" !a_!,", " !a_!,"),
        (" !a_! ", " BUND2 "),
        (" !a-,", " !a-,"),
        (" !a~,", " !a~,"),
    ):
        assert lib_con.execute(f"SELECT {b_sql} FROM (SELECT ? AS raw)", [raw_in]).fetchone() == (exp,)


def test_global_data_dir_and_pytest_cache_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _global_data_dir APPDATA/home fallbacks outside pytest and pytest global factory cache keying."""
    orig_g_fac = lib_mod._G_FAC
    monkeypatch.delenv("FUSED_DATA_DIR", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    appdata = tmp_path / "appdata_nested"
    st = ProjectStore(":memory:", in_memory=True)
    try:
        lib_mod._G_FAC = None
        monkeypatch.setenv("APPDATA", str(appdata))
        SynonymStore(st)
        assert (appdata / "FUSE" / "global_libraries.sqlite").is_file()
        assert lib_mod._G_FAC is not None
        lib_mod._G_FAC.kw["bind"].dispose()

        lib_mod._G_FAC = None
        monkeypatch.delenv("APPDATA", raising=False)
        fake_home = tmp_path / "fake_home"
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        SynonymStore(st)
        assert (fake_home / ".fuse" / "global_libraries.sqlite").is_file()
        assert lib_mod._G_FAC is not None
        lib_mod._G_FAC.kw["bind"].dispose()
    finally:
        lib_mod._G_FAC = orig_g_fac
        st.close()

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "1")
    nested_dir = tmp_path / "nested" / "gdir"
    monkeypatch.setenv("FUSED_DATA_DIR", str(nested_dir))
    st_pt = ProjectStore(tmp_path / "pt_proj")
    st_pt.initialize_layout("PT")
    try:
        s1 = SynonymStore(st_pt)
        assert (nested_dir / "global_libraries.sqlite").is_file()
        monkeypatch.setenv("FUSED_DATA_DIR", "".join([str(nested_dir.parent), os.sep, "gdir"]))
        s2 = SynonymStore(st_pt)
        assert s2.global_session_factory is s1.global_session_factory
        monkeypatch.setenv("FUSED_DATA_DIR", str(tmp_path / "nested" / "gdir_b"))
        s3 = SynonymStore(st_pt)
        assert s3.global_session_factory is not s1.global_session_factory
    finally:
        st_pt.close()


def test_synonym_store_overlay_posargs_seed_and_pagination(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify overlay canonical filtering, positional args, seed checks, key order, and list pagination."""
    seed_dir = tmp_path / "seed_res" / "libraries" / "seed"
    seed_dir.mkdir(parents=True)
    (seed_dir / "company_legal_forms.csv").write_text(
        "term,canonical,variants\ncorp,Corporation,corp.\nempty_canon,,v\n", encoding="utf-8"
    )
    monkeypatch.setattr("fused_engine.libraries.resolve_resources_dir", lambda: tmp_path / "seed_res")

    st = SynonymStore(temp_project_store)
    assert st.last_export_count == 0
    st.create_synonym("address_terms", "st_pre", "Street", ["st_pre"], "".join(["glo", "bal"]))
    st.create_synonym("zz_custom", "z1", "ZCanon", [], "global")
    comp_rows, comp_total = st.list_synonyms(category="company_suffixes")
    assert comp_total == 1
    assert comp_rows[0].term == "corp"
    assert not any(r.term == "empty_canon" for r in st.list_synonyms()[0])

    st.create_synonym("person_names", "bill", "William", scope="project")
    pn_rows, _ = st.list_synonyms(category="".join(["person_", "names"]))
    assert any(r.term == "bill" for r in pn_rows)

    st.create_synonym("ov_cat", "g_in_pt", "SharedTerm", ["g_in_pt"], "global")
    st.create_synonym("ov_cat", "p_other", "Other", ["SharedTerm"], "project")
    st.create_synonym("ov_cat", "p_canon", "MidCanon", ["p_canon"], "project")
    st.create_synonym("ov_cat", "g_low", "ZzzCanon", ["midcanon", "  ", ""], "global")
    st.create_synonym("ov_cat", "g_high", "AaaCanon", ["midcanon"], "global")
    ov_map = st.get_canonical_mapping("ov_cat")
    assert "g_in_pt" not in ov_map
    assert "midcanon" not in ov_map

    st.create_synonym("ord_cat", "ab", "VERY_LONG_CANON_VALUE", ["ab"], "project")
    st.create_synonym("ord_cat", "abcd", "S", ["abcd"], "project")
    assert list(st.get_canonical_mapping("ord_cat").keys()) == ["abcd", "ab"]

    for i in range(55):
        st.create_synonym("page_cat", f"p_{i:02d}", f"Canon_{i}", [f"v_{i}"], "project")
    def_items, def_total = st.list_synonyms(category="page_cat")
    assert def_total == 55
    assert len(def_items) == 50
    sliced, _ = st.list_synonyms(category="page_cat", offset=2, limit=3)
    assert [x.term for x in sliced] == ["p_02", "p_03", "p_04"]


def test_import_alias_headers_and_scope_isolation(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify CSV/TSV delimiter/header aliases and project-only scope matching on import."""
    st = SynonymStore(temp_project_store)
    tsv_comma_hdr = tmp_path / "comma_hdr.tsv"
    tsv_comma_hdr.write_text('term\tcanonical\tvariants\textra,col\nt_tsv\tCanonTSV\t"v1,v2"\tok\n', encoding="utf-8")
    assert st.import_csv(tsv_comma_hdr, category="tsv_hdr") == 1
    assert st.get_canonical_mapping("tsv_hdr")["v2"] == "CanonTSV"

    alias_csv = tmp_path / "aliases.csv"
    alias_csv.write_text("\n".join(["key,replacement", ",SkipBlank", "k1,Rep1"]) + "\n", encoding="utf-8")
    assert st.import_csv(alias_csv, category="alias_cat") == 1
    for hdr, expected_val in (("raw,target\nr1,Tgt1\n", "Tgt1"), ("variant,target\nv1,Tgt2\n", "Tgt2")):
        f_alias = tmp_path / f"{hdr.splitlines()[0].split(',')[0].strip()}.csv"
        f_alias.write_text(hdr, encoding="utf-8")
        assert st.import_csv(f_alias, category="alias_cat") == 1
        assert st.get_canonical_mapping("alias_cat")[hdr.splitlines()[1].split(",")[0].lower()] == expected_val
    syn_only = tmp_path / "synonym_only.csv"
    syn_only.write_text("synonym\nOnlyRaw\n", encoding="utf-8")
    assert st.import_csv(syn_only, category="alias_cat") == 1
    syn_rows, _ = st.list_synonyms(category="alias_cat", search="onlyraw")
    assert syn_rows[0].canonical == "OnlyRaw"

    with temp_project_store.get_sqlite_session() as sess:
        sess.add(
            Synonym(
                id=_uuid7_str(),
                category="scope_cat",
                term="shared_t",
                canonical="GlobalRow",
                variants_json=["shared_t"],
                scope="global",
            )
        )
        sess.commit()
    scope_csv = tmp_path / "scope_test.csv"
    scope_csv.write_text("term,canonical\nshared_t,ProjectRow\n", encoding="utf-8")
    assert st.import_csv(scope_csv, category="scope_cat") == 1
    with temp_project_store.get_sqlite_session() as sess:
        rows = sess.scalars(select(Synonym).where(Synonym.category == "scope_cat", Synonym.term == "shared_t")).all()
        assert {(r.scope, r.canonical) for r in rows} == {("global", "GlobalRow"), ("project", "ProjectRow")}


def test_export_limits_seed_skip_and_atomic_write_errors(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify export default limit, seed skip when categories exist, nested mkdir, and atomic OSError cleanup."""
    import csv
    import io

    st = SynonymStore(temp_project_store)
    for i in range(55):
        st.create_synonym("exp_lim", f"e_{i:02d}", f"EC_{i}", [f"ev_{i}"], "project")
    lim_csv = st.export_library_to_csv(category="exp_lim", unconstrained_export=False)
    assert isinstance(lim_csv, str)
    parsed_lim = list(csv.DictReader(io.StringIO(lim_csv)))
    assert len(parsed_lim) == 50
    assert json.loads(parsed_lim[0]["variants"]) == ["ev_0"]

    seed_calls = 0
    orig_seed = st.seed_default_libraries

    def _spy_seed() -> None:
        nonlocal seed_calls
        seed_calls += 1
        orig_seed()

    monkeypatch.setattr(st, "seed_default_libraries", _spy_seed)
    st.export_library_to_csv(category="no_such_cat")
    assert seed_calls == 0

    nested_out = tmp_path / "deep" / "sub" / "exported.csv"
    assert st.export_library_to_csv(destination_path=nested_out, category="exp_lim") == nested_out.resolve()
    assert nested_out.is_file()

    monkeypatch.setattr(Path, "write_text", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(FuseProblemError) as write_exc:
        st.export_library_to_csv(destination_path=tmp_path / "fail_dir" / "bad.csv", category="exp_lim")
    assert write_exc.value.status_code == 400
    assert write_exc.value.code == "INVALID_EXPORT_PATH"


def test_synonym_store_crud_and_import_retry_on_sqlite_lock(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify @retriable_uow retries transient SQLITE_BUSY errors on create_synonym, delete_synonym, and import_csv."""
    monkeypatch.setattr("fused_engine.storage.database.time.sleep", lambda _d: None)
    st = SynonymStore(temp_project_store)

    def _fail_once_on_session(fn: Any) -> Any:
        attempts = 0
        orig_get = st._get_session

        @contextmanager
        def _flaky(scope: str = "project") -> Generator[Any, None, None]:
            nonlocal attempts
            attempts += 1
            with orig_get(scope) as sess:
                if attempts == 1:
                    monkeypatch.setattr(
                        sess,
                        "execute",
                        lambda *_a, **_kw: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
                    )
                    monkeypatch.setattr(
                        sess,
                        "scalars",
                        lambda *_a, **_kw: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
                    )
                yield sess

        monkeypatch.setattr(st, "_get_session", _flaky)
        try:
            res = fn()
        finally:
            monkeypatch.setattr(st, "_get_session", orig_get)
        assert attempts == 2
        return res

    created = _fail_once_on_session(lambda: st.create_synonym("retry_cat", "rt", "RetryCanon", ["rv"], "project"))
    assert created.canonical == "RetryCanon"
    assert _fail_once_on_session(lambda: st.delete_synonym(created.id)) is True

    csv_p = tmp_path / "retry.csv"
    csv_p.write_text("term,canonical\nr_imp,RetryImp\n", encoding="utf-8")
    assert _fail_once_on_session(lambda: st.import_csv(csv_p, category="retry_cat")) == 1
