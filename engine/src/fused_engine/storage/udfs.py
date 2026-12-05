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

    p, a = _dm(s)
    return [] if not p else ([p] if a in ("", p) else [p, a])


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


def register_phonetic_udfs(con: duckdb.DuckDBPyConnection) -> None:
    from fused_engine.storage import store as _store_mod

    with suppress(Exception):
        con.execute("PRAGMA autoinstall_known_extensions=false; PRAGMA autoload_known_extensions=false;")
    if not _ok(con, "SELECT double_metaphone('Smith');"):
        d = _store_mod._find_bundled_extension_dir()
        f = d / "splink_udfs.duckdb_extension" if d else None
        if f and f.is_file():
            _ok(con, f"LOAD {sql_str(f.as_posix())};")
