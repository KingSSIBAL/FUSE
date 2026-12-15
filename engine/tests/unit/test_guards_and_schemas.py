"""Unit tests for API guards and schemas.

Covers:
- FUSED_TOKEN Bearer timing-safe fail-closed authentication and Host header allowlist
- S-10 RFC 9457 application/problem+json exception handlers and remediation
- CustomORJSONResponse >64-bit integer / NaN / dataclass coercion
- S-03 / G-02 TicketStore, CSP, and blinding guards
- C-03 FuseBaseModel extra forbidden and schema bounds
- duckdb drop_rel catalog error prevention
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import duckdb
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

import fused_engine.ingest as ing_mod
from fused_engine.api.deps import set_active_store
from fused_engine.api.responses import CustomORJSONResponse
from fused_engine.api.routers.review import TicketStore, split_pair_id
from fused_engine.app import create_app
from fused_engine.errors import FuseProblemError, default_code_and_remediation
from fused_engine.schemas import (
    BridgeResolveRequest,
    ColumnSchema,
    ExportRequest,
    FrequencyItem,
    FuseBaseModel,
    HealthResponse,
    LabelSetCreateRequest,
    LttThresholdsRequest,
    PredictRequest,
    ProblemDetails,
    ProjectCreateRequest,
    ReviewLabelSubmitRequest,
    ReviewRoundCreateRequest,
    SystemInfoResponse,
    TrainModelRequest,
)
from fused_engine.sqlutil import drop_rel

if TYPE_CHECKING:
    from httpx import AsyncClient

    from fused_engine.storage.store import ProjectStore


class _StrictDummy(FuseBaseModel):
    name: str
    count: int


def test_c03_fuse_base_model_extra_forbid_and_schema_bounds() -> None:
    """Verify C-03 FuseBaseModel rejects unknown fields/invalid assignments and enforces schema bounds."""
    m = _StrictDummy(name="ok", count=5)
    with pytest.raises(ValidationError) as exc:
        _StrictDummy.model_validate({"name": "ok", "count": 5, "bogus": "x"})
    assert any(e["type"] == "extra_forbidden" for e in exc.value.errors())
    bad_val: Any = "bad"
    with pytest.raises(ValidationError):
        m.count = bad_val

    valid_invalid_cases: list[tuple[type[FuseBaseModel], dict[str, Any], dict[str, Any]]] = [
        (ProblemDetails, {"title": "NF", "status": 404}, {"title": "E", "status": 500, "extra": 1}),
        (HealthResponse, {}, {"extra": "x"}),
        (
            SystemInfoResponse,
            {
                "version": "0.1.0",
                "ram_total_bytes": 16,
                "ram_available_bytes": 8,
                "duckdb_memory_limit_bytes": 4,
                "threads": 8,
                "is_low_memory": False,
            },
            {"version": "0.1.0"},
        ),
        (ColumnSchema, {"name": "fn", "type": "VARCHAR"}, {"name": "fn", "type": "INT", "x": 1}),
        (ProjectCreateRequest, {"name": "P", "path": "/p"}, {"name": "P", "path": "/p", "x": 1}),
        (ProjectCreateRequest, {"name": "P", "path": "/p", "seed": 0}, {"name": "P", "path": "/p", "seed": -1}),
        (
            ProjectCreateRequest,
            {"name": "P", "path": "/p", "seed": 2_147_483_647},
            {"name": "P", "path": "/p", "seed": 2_147_483_648},
        ),
        (LttThresholdsRequest, {"max_weight": 0.5}, {"max_weight": 0.0}),
        (LabelSetCreateRequest, {"name": "GT", "kind": "human"}, {"name": "GT", "kind": "bad"}),
        (
            ExportRequest,
            {"destination_path": "o.parquet", "export_type": "clusters", "format": "parquet"},
            {"destination_path": "o.txt", "format": "txt"},
        ),
        (BridgeResolveRequest, {"action": "merge"}, {"action": "delete"}),
        (
            FrequencyItem,
            {"value": "v", "count": 10, "percentage": 50.0},
            {"value": "v", "count": 1, "percentage": 105.0},
        ),
        (TrainModelRequest, {"kind": "em", "seed": 42}, {"kind": "em", "seed": -1}),
        (PredictRequest, {"model_version": "v1", "mode": "pool"}, {"model_version": "v1", "mode": "stream"}),
    ]
    for cls, valid_kw, invalid_kw in valid_invalid_cases:
        _ = cls(**valid_kw)
        with pytest.raises(ValidationError):
            cls(**invalid_kw)

    for ok_sc in (None, 0.0, 1.0):
        req = ReviewLabelSubmitRequest(
            label_set_id="ls1",
            uid_l="1",
            src_l="a",
            uid_r="2",
            src_r="b",
            clerical_match_score=ok_sc,
            queue_source="bridge",
        )
        assert req.clerical_match_score == ok_sc
    for bad_sc in (-0.01, 1.01):
        with pytest.raises(ValidationError):
            ReviewLabelSubmitRequest(
                label_set_id="ls1", uid_l="1", src_l="a", uid_r="2", src_r="b", clerical_match_score=bad_sc
            )
    for bad_sz in (0, 1001):
        with pytest.raises(ValidationError):
            ReviewRoundCreateRequest(label_set_id="ls1", sample_size=bad_sz)


@pytest.mark.parametrize(
    ("exc", "status_code", "code"),
    [
        (HTTPException(404, "Missing"), 404, "FUSE_NOT_FOUND"),
        (
            FuseProblemError(409, "Locked", code="PROJECT_LOCKED", remediation="Close other FUSE window."),
            409,
            "PROJECT_LOCKED",
        ),
        (ing_mod.UnsupportedFormatError("x"), 400, "UNSUPPORTED_FORMAT"),
        (ing_mod.LegacyExcelFormatError("x"), 422, "LEGACY_EXCEL_FORMAT"),
        (ing_mod.EmptyFileError("x"), 422, "EMPTY_FILE"),
        (ing_mod.SheetNotFoundError("x"), 422, "SHEET_NOT_FOUND"),
        (ing_mod.CorruptedFileError("x"), 422, "CORRUPTED_FILE"),
    ],
)
def test_s10_rfc9457_problem_details_and_orjson_bigint_coercion(exc: Exception, status_code: int, code: str) -> None:
    """Verify S-10 RFC 9457 application/problem+json + remediation and CustomORJSONResponse >64-bit integer coercion."""
    app = create_app()
    app.add_api_route("/err_test", lambda: (_ for _ in ()).throw(exc))
    resp = TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False).get("/err_test")
    body = resp.json()
    assert resp.status_code == status_code
    assert resp.headers["content-type"].startswith("application/problem+json")
    assert body["status"] == status_code
    assert body["code"] == code
    assert body["remediation"]

    huge_pos, huge_neg = (1 << 80) + 7, -(1 << 80) - 9
    rendered = json.loads(
        CustomORJSONResponse({"pos": huge_pos, "neg": huge_neg, "safe": 42, "flag": True}).render(
            {"pos": huge_pos, "neg": huge_neg, "safe": 42, "flag": True}
        )
    )
    assert rendered == {"pos": str(huge_pos), "neg": str(huge_neg), "safe": 42, "flag": True}

    @dataclass
    class _BigBox:
        over53: int
        over64: int

    dc_rendered = json.loads(CustomORJSONResponse(None).render({"box": _BigBox((1 << 54) + 3, huge_neg)}))
    assert dc_rendered == {"box": {"over53": str((1 << 54) + 3), "over64": str(huge_neg)}}


@pytest.mark.asyncio
async def test_h03_host_header_allowlist_and_fail_closed_bearer_auth(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify H-03 strict loopback Host header allowlist, fail-closed FUSED_TOKEN Bearer auth, and project-open check."""
    for ok_host in ("127.0.0.1:8123", "localhost:8000", "[::1]:9000", "[::1]"):
        assert (await client.get("/health", headers={"Host": ok_host})).status_code == 200
    for bad_host in ("evil.example", "testserver", "[::2]:8000", "127.0.0.1:abc", ""):
        r_host = await client.get("/health", headers={"Host": bad_host})
        assert r_host.status_code == 400
        assert r_host.json()["code"] == "INVALID_HOST_HEADER"

    monkeypatch.setenv("FUSED_TOKEN", "tok-secret-1")
    r401 = await client.get("/api/v1/system/info")
    assert r401.status_code == 401
    assert r401.headers.get("www-authenticate") == "Bearer"
    assert r401.json()["code"] == "FUSE_UNAUTHORIZED"
    assert (await client.get("/api/v1/system/info", headers={"Authorization": "Bearer wrong-tok"})).status_code == 401
    assert (
        await client.get("/api/v1/system/info", headers={"Authorization": "Bearer tok-secret-1"})
    ).status_code == 200

    monkeypatch.delenv("FUSED_TOKEN", raising=False)
    r_unset = await client.get("/api/v1/system/info", headers={"Authorization": "Bearer tok-secret-1"})
    assert r_unset.status_code == 401
    assert r_unset.headers.get("www-authenticate") == "Bearer"
    monkeypatch.setenv("FUSED_TOKEN", "   ")
    assert (await client.get("/api/v1/system/info")).status_code == 401
    monkeypatch.setenv("FUSED_TOKEN", "pytest-default-fused-token")

    try:
        set_active_store(None)
        r409 = await client.get("/api/v1/projects/stages")
        assert r409.status_code == 409
        assert r409.json()["code"] == "PROJECT_NOT_OPEN"
    finally:
        set_active_store(temp_project_store)


@pytest.mark.asyncio
async def test_s03_g02_slt_ticket_csp_and_blinding(client: AsyncClient) -> None:
    """Verify S-03/G-02 TicketStore nonce/CSP/blinding and pair splitting."""
    assert split_pair_id("srcA:u1:srcB:u:2") == ("srcA", "u1", "srcB", "u:2")

    ts = TicketStore(max_capacity=8)
    ts.issue_ticket_with_nonce(record_id="expired", ttl_seconds=-1.0)
    tid, nonce = ts.issue_ticket_with_nonce(record_id="live", ttl_seconds=60.0)
    entry = ts.validate_and_consume(tid)
    assert len(bytes.fromhex(nonce)) >= 16
    assert entry is not None
    assert entry["nonce"] == nonce
    assert ts.validate_and_consume(tid) is None

    for bad_round in ("../x", "a;b", "a" * 65):
        assert (
            await client.get("/api/v1/review/tool-ticket", params={"record_id": "1:2", "round_id": bad_round})
        ).status_code == 422

    tk_resp = await client.get(
        "/api/v1/review/tool-ticket", params={"record_id": "1:2", "round_id": "r_ok-1", "show_predictions": False}
    )
    tk = tk_resp.json()
    pg = await client.get(tk["url"])
    csp = pg.headers.get("content-security-policy", "")
    assert tk_resp.status_code == 200
    assert pg.status_code == 200
    assert f"script-src 'nonce-{tk['nonce']}'" in csp
    assert "frame-ancestors http://tauri.localhost" in csp
    assert "x-frame-options" not in pg.headers
    assert "scores-hidden" in pg.text
    assert (await client.get(tk["url"])).status_code == 401


def test_duckdb_drop_rel_catalog_error_prevention(temp_project_store: ProjectStore) -> None:
    """Verify drop_rel drops tables safely without DuckDB CatalogException."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE norm_test_catalog (id INT, val VARCHAR)")
    with pytest.raises(duckdb.CatalogException):
        con.execute("DROP VIEW IF EXISTS norm_test_catalog")
    drop_rel(con, "norm_test_catalog")
    res = con.execute("SELECT 1 FROM information_schema.tables WHERE table_name = 'norm_test_catalog'").fetchone()
    assert res is None


def test_responses_custom_orjson_default_types_and_errors() -> None:
    """Cover api/responses.py custom_orjson_default primitive/object encoders and TypeError guard."""
    import datetime
    import decimal
    import uuid
    from pathlib import Path

    from fused_engine.api.responses import custom_orjson_default

    uid = uuid.UUID("12345678-1234-5678-1234-567812345678")
    p = Path("sub/file.txt")
    assert custom_orjson_default(uid) == str(uid)
    assert custom_orjson_default(p) == str(p)
    assert custom_orjson_default(decimal.Decimal("2.5")) == 2.5
    assert custom_orjson_default(decimal.Decimal("NaN")) is None
    assert sorted(custom_orjson_default({1, 2})) == [1, 2]
    assert custom_orjson_default(frozenset([9])) == [9]
    assert custom_orjson_default(b"hi\xff") == "hi\ufffd"
    assert custom_orjson_default(HealthResponse()) == HealthResponse().model_dump(mode="json")
    dt = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.UTC)
    assert custom_orjson_default(dt) == dt.isoformat()

    class _PyDictObj:
        __slots__ = ()

        def to_pydict(self) -> dict[str, int]:
            return {"big": 1 << 53}

    class _AsPyObj:
        __slots__ = ()

        def as_py(self) -> int:
            return 7

    class _DictAttrObj:
        def __init__(self) -> None:
            self.x = 42

    class _SlotsOnly:
        __slots__ = ()

    assert custom_orjson_default(_PyDictObj()) == {"big": 1 << 53}
    assert custom_orjson_default(_AsPyObj()) == 7
    assert custom_orjson_default(_DictAttrObj()) == {"x": 42}
    with pytest.raises(TypeError, match="not JSON serializable"):
        custom_orjson_default(_SlotsOnly())


def test_responses_js_safe_max_and_orjson_render_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover api/responses.py _JS_SAFE_MAX exact boundaries, scalar/container coercion, and PydanticSerializationError."""
    import decimal

    import pydantic_core

    class _PyDictObj:
        __slots__ = ()

        def to_pydict(self) -> dict[str, int]:
            return {"big": 1 << 53}

    class _SlotsOnly:
        __slots__ = ()

    safe_max = (1 << 53) - 1
    over_max = 1 << 53
    payload: dict[Any, Any] = {
        "safe_pos": safe_max,
        "safe_neg": -safe_max,
        "over_pos": over_max,
        "over_neg": -over_max,
        "flag": True,
        "dec": decimal.Decimal("3.25"),
        "dec_nan": decimal.Decimal("NaN"),
        "raw_bytes": b"ok\xff",
        "inf": float("inf"),
        "nan": float("nan"),
        "model": _StrictDummy(name="m", count=over_max),
        "tup": (safe_max, over_max),
        "fset": frozenset([7]),
        "pydict": _PyDictObj(),
        over_max: "big_key",
    }
    rendered = json.loads(CustomORJSONResponse(None).render(payload))
    assert rendered["safe_pos"] == safe_max
    assert rendered["safe_neg"] == -safe_max
    assert rendered["over_pos"] == str(over_max)
    assert rendered["over_neg"] == str(-over_max)
    assert rendered["flag"] is True
    assert rendered["dec"] == 3.25
    assert rendered["dec_nan"] is None
    assert rendered["raw_bytes"] == "ok\ufffd"
    assert rendered["inf"] is None
    assert rendered["nan"] is None
    assert rendered["model"] == {"name": "m", "count": str(over_max)}
    assert rendered["tup"] == [safe_max, str(over_max)]
    assert rendered["fset"] == [7]
    assert rendered["pydict"] == {"big": str(over_max)}
    assert rendered[str(over_max)] == "big_key"

    with pytest.raises(TypeError):
        CustomORJSONResponse(None).render({"bad": _SlotsOnly()})

    monkeypatch.setattr(
        pydantic_core,
        "to_json",
        lambda *_a, **_kw: (_ for _ in ()).throw(pydantic_core.PydanticSerializationError("custom failure")),
    )
    with pytest.raises(pydantic_core.PydanticSerializationError, match="custom failure"):
        CustomORJSONResponse(None).render({"ok": 1})


def test_responses_edge_containers_leaf_types_and_serialize_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover standalone dict/list/tuple/set big-int coercion, leaf types, dataclass-type guard, and TypeError paths."""
    import datetime
    import uuid
    from pathlib import Path

    import pydantic_core

    from fused_engine.api.responses import custom_orjson_default

    over_max = 1 << 53
    resp = CustomORJSONResponse({"ok": 1})
    assert resp.media_type == "application/json"
    assert resp.headers["content-type"] == "application/json"

    assert json.loads(resp.render({"a": over_max})) == {"a": str(over_max)}
    assert json.loads(resp.render({over_max: "a"})) == {str(over_max): "a"}
    assert json.loads(resp.render([over_max])) == [str(over_max)]
    assert json.loads(resp.render((over_max,))) == [str(over_max)]
    assert json.loads(resp.render({over_max})) == [str(over_max)]
    assert json.loads(resp.render(_StrictDummy(name="m", count=over_max))) == {"name": "m", "count": str(over_max)}

    uid = uuid.UUID("12345678-1234-5678-1234-567812345678")
    leaf_payload: dict[str, Any] = {
        "s": "ok",
        "f": 1.5,
        "b": False,
        "n": None,
        "u": uid,
        "p": Path("a/b"),
        "d": datetime.date(2026, 2, 3),
        "t": datetime.time(4, 5, 6),
    }
    leaf_out = json.loads(resp.render(leaf_payload))
    assert (leaf_out["d"], leaf_out["t"], leaf_out["n"]) == ("2026-02-03", "04:05:06", None)
    mixed_out = json.loads(resp.render({**leaf_payload, "over": over_max}))
    assert (mixed_out["over"], mixed_out["u"]) == (str(over_max), str(uid))

    @dataclass
    class _DcType:
        x: int

    with pytest.raises(TypeError):
        resp.render(_DcType)

    class _FakeCallableAttrs:
        model_dump = "not_callable"
        isoformat = 123

        def __init__(self) -> None:
            self.ok = True

    assert custom_orjson_default(_FakeCallableAttrs()) == {"ok": True}

    for msg in ("Unable to serialize unknown type", "Value is not JSON serializable"):
        monkeypatch.setattr(
            pydantic_core,
            "to_json",
            lambda *_a, _m=msg, **_kw: (_ for _ in ()).throw(pydantic_core.PydanticSerializationError(_m)),
        )
        with pytest.raises(TypeError, match=r"serialize|serializable"):
            resp.render({"ok": 1})


def test_errors_default_remediation_rules_and_problem_error_edges() -> None:
    """Verify all status defaults, detail rules, keyword-only guard, and unknown-status title fallback."""
    status_defaults = (
        (400, "FUSE_BAD_REQUEST"),
        (401, "FUSE_UNAUTHORIZED"),
        (403, "FUSE_FORBIDDEN"),
        (404, "FUSE_NOT_FOUND"),
        (405, "METHOD_NOT_ALLOWED"),
        (409, "FUSE_CONFLICT"),
        (422, "FUSE_VALIDATION_ERROR"),
        (500, "FUSE_INTERNAL_ERROR"),
        (503, "SERVICE_UNAVAILABLE"),
        (507, "DISK_FULL"),
        (418, "FUSE_ERROR"),
    )
    for status, expected_code in status_defaults:
        code, rem = default_code_and_remediation(status, "")
        assert code == expected_code
        assert rem

    detail_cases = (
        (409, "No project open", "PROJECT_NOT_OPEN"),
        (400, "No project open", "FUSE_BAD_REQUEST"),
        (409, "project lock active", "PROJECT_LOCKED"),
        (400, "project lock active", "FUSE_BAD_REQUEST"),
        (400, "path traversal blocked", "PATH_TRAVERSAL_DETECTED"),
        (422, "legacy excel file", "LEGACY_EXCEL_FORMAT"),
        (400, "bad .xls upload", "LEGACY_EXCEL_FORMAT"),
        (400, "unsupported format", "UNSUPPORTED_FORMAT"),
        (400, "unsupported extension", "UNSUPPORTED_FORMAT"),
        (404, "missing source table", "SOURCE_NOT_FOUND"),
        (404, "missing dataset", "SOURCE_NOT_FOUND"),
        (400, "missing source table", "FUSE_BAD_REQUEST"),
        (404, "missing column", "COLUMN_NOT_FOUND"),
        (400, "missing column", "FUSE_BAD_REQUEST"),
        (404, "profiling in progress", "PROFILE_IN_PROGRESS"),
        (400, "profiling in progress", "FUSE_BAD_REQUEST"),
        (404, "profile missing", "PROFILE_NOT_FOUND"),
        (400, "profile missing", "FUSE_BAD_REQUEST"),
        (400, "bad identifier", "INVALID_IDENTIFIER"),
        (422, "bad identifier", "INVALID_IDENTIFIER"),
        (404, "bad identifier", "FUSE_NOT_FOUND"),
        (400, "missing equi-join", "BLOCKING_NO_EQUI_JOIN"),
        (422, "need equality anchor", "BLOCKING_NO_EQUI_JOIN"),
        (404, "missing equi-join", "FUSE_NOT_FOUND"),
    )
    for status, detail, expected_code in detail_cases:
        assert default_code_and_remediation(status, detail)[0] == expected_code

    unknown = FuseProblemError(status_code=599, detail="custom failure")
    assert unknown.title == "HTTP Error"
    assert unknown.code == "FUSE_ERROR"
    assert unknown.problem_type == "https://fuse.local/problems/fuse-error"
    assert unknown.context == {}

    explicit = FuseProblemError(
        400,
        "bad",
        title="Custom Title",
        code="MY_CODE",
        remediation="Fix it.",
        problem_type="https://fuse.local/problems/custom",
        context={"field": "x"},
        headers={"X-Err": "1"},
    )
    assert (explicit.title, explicit.code, explicit.remediation) == ("Custom Title", "MY_CODE", "Fix it.")
    assert (explicit.problem_type, explicit.context, explicit.headers) == (
        "https://fuse.local/problems/custom",
        {"field": "x"},
        {"X-Err": "1"},
    )

    ctor: Any = FuseProblemError
    with pytest.raises(TypeError):
        ctor(400, "bad", "positional-title")
