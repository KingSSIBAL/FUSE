"""Lazy-imported phone and phonetic normalization UDF helpers (PA1-A2-06)."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Any

from fused_engine.sqlutil import sql_str

if TYPE_CHECKING:
    import duckdb

_SX = str.maketrans("AEIOUYHWBFPVCSKGJQXZDTLMNR", "000000**111122222222334556")


def _format_phone_e164(raw: str | None, region: str | None = None) -> str | None:
    if raw is None or not (txt := str(raw).strip()):
        return None
    import phonenumbers

    reg = "GB" if (r := (region or "").strip().upper()) == "UK" else r
    with suppress(phonenumbers.NumberParseException):
        if phonenumbers.is_possible_number(parsed := phonenumbers.parse(txt, reg or None)):
            return str(phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164))
    return None


def double_metaphone(val: Any) -> list[str] | None:
    if val is None:
        return None
    s = (val if isinstance(val, str) else str(val)).strip()
    if not s:
        return []
    from doublemetaphone import doublemetaphone as _dm

    prim, alt = list[str](), list[str]()
    for w in s.split():
        p, a = _dm(w)
        if p:
            prim.append(p)
            alt.append(a or p)
    if not prim:
        return []
    p_str, a_str = " ".join(prim), " ".join(alt)
    return [p_str] if a_str == p_str else [p_str, a_str]


def soundex(val: str | None) -> str | None:
    if val is None or not (ls := [c for c in str(val).upper() if "A" <= c <= "Z"]):
        return None if val is None else ""
    out = [ls[0]]
    p = chr(_SX[ord(ls[0])])
    for c in (chr(_SX[ord(x)]) for x in ls[1:] if chr(_SX[ord(x)]) != "*"):
        if c not in ("0", p):
            out.append(c)
        p = c
    return "".join(out)[:4].ljust(4, "0")


def _ok(con: duckdb.DuckDBPyConnection, q: str) -> bool:
    with suppress(Exception):
        return con.execute(q) is not None
    return False


def _load_verified_splink_udfs(con: duckdb.DuckDBPyConnection) -> None:
    import duckdb as _duckdb

    from fused_engine.storage import duckdb_runtime as _rt
    from fused_engine.storage import store as _store_mod

    if _ok(con, "SELECT double_metaphone('Smith');"):
        return
    ext_dir = _store_mod._find_bundled_extension_dir()
    if ext_dir is None or not (ef := ext_dir / "splink_udfs.duckdb_extension").is_file():
        return
    ver, plat_dir = _duckdb.__version__, _rt.duckdb_platform_dir()
    _rt.verify_bundled_extension_sha256(
        ef,
        ver=ver,
        plat_dir=plat_dir,
        app_dir=_rt._fused_appdir(),
        from_env=_rt.is_env_extension_dir(ext_dir, ver, plat_dir),
    )
    _ok(con, f"LOAD {sql_str(ef.as_posix())};")


def register_phonetic_udfs(con: duckdb.DuckDBPyConnection) -> None:
    with suppress(Exception):
        con.execute("PRAGMA autoinstall_known_extensions=false; PRAGMA autoload_known_extensions=false;")
    try:
        _load_verified_splink_udfs(con)
    finally:
        with suppress(Exception):
            con.execute("SET allow_community_extensions = false;")
