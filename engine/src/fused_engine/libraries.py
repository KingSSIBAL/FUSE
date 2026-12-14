"""Synonym libraries: SQLite project/global overlays, CSV seed/import, DuckDB SQL replacer, and CSV export."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import threading
import unicodedata
import uuid
import weakref
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from fused_engine.errors import FuseProblemError
from fused_engine.export import resolve_export_destination
from fused_engine.ingest import sniff_csv_charset, validate_local_file_path
from fused_engine.sqlutil import replace_atomic, resolve_resources_dir, sql_str
from fused_engine.storage.database import create_session_factory, create_sqlite_engine, init_db, retriable_uow
from fused_engine.storage.models import Synonym, _utc_now, _uuid7_str

_G_FAC: Any = None
_G_FAC_LOCK = threading.Lock()
_SEEDS: dict[str, str] = {
    "company_suffixes": "company_legal_forms.csv",
    "address_terms": "address_terms.csv",
    "person_names": "person_given_names.csv",
}
_FORMULA_INJECTION_RE = re.compile(r"^(?:[=+\-@\t\r\n\x0b\x0c]|[\s\u200b\ufeff]*[=+\-@])")
_ALLOWED_LIBRARY_EXTENSIONS: frozenset[str] = frozenset({".csv", ".tsv", ".tab"})
_NFKC_COMPAT_FROM = "".join(chr(c) for c in range(0xFF01, 0xFF5F)) + "\u3000\u00a0"
_NFKC_COMPAT_TO = "".join(chr(c) for c in range(0x21, 0x7F)) + "  "
_NFKC_LIGATURES: tuple[tuple[str, str], ...] = (
    ("\ufb00", "ff"),
    ("\ufb01", "fi"),
    ("\ufb02", "fl"),
    ("\ufb03", "ffi"),
    ("\ufb04", "ffl"),
    ("\ufb05", "st"),
    ("\ufb06", "st"),
)


def compile_nfkc_sql(input_expr: str) -> str:
    # ponytail: 103-char SQL NFKC subset for direct SQL tests; full UAX #15 NFKC runs in normalize.py PyArrow pass; replace if DuckDB adds native nfkc().
    cur = f"nfc_normalize(translate(CAST({input_expr} AS VARCHAR), {sql_str(_NFKC_COMPAT_FROM)}, {sql_str(_NFKC_COMPAT_TO)}))"
    for lig, rep in _NFKC_LIGATURES:
        cur = f"REPLACE({cur}, {sql_str(lig)}, {sql_str(rep)})"
    return cur


def _sanitize_formula(val: str) -> str:
    return f"'{val}" if val and _FORMULA_INJECTION_RE.match(val) else val


def _norm_term(s: str) -> str:
    return unicodedata.normalize("NFKC", str(s)).lower().strip()


def _ph_sql(idx: int) -> str:
    digits = " || ".join(f"chr({16 + int(ch)})" for ch in str(idx))
    return f"chr(1) || {digits} || chr(3)"


def _compile_match_chunk_expr(items: list[tuple[int, str, str]]) -> str:
    nw, e = "[^\\p{L}\\p{N}_]", "__v"
    for idx, v, _ in items:
        ev = re.escape(v.replace("\x01", "\x01\x02"))
        w0, w1 = v[0].isalnum() or v[0] == "_", v[-1].isalnum() or v[-1] == "_"
        b0, b1 = (nw if w0 else "\\s"), (nw if (w0 or w1) else "\\s")
        ps = f"(?i)(^|{b0}){ev}({b1}|$)".replace("'", "''")
        sr = f"'\\1' || {_ph_sql(idx)} || '\\2'"
        e = f"REGEXP_REPLACE(REGEXP_REPLACE({e}, '{ps}', {sr}, 'g'), '{ps}', {sr}, 'g')"
    return e


def _compile_unshield_chunk_expr(items: list[tuple[int, str, str]]) -> str:
    e = "__v"
    for idx, _, c in items:
        cs = str(c).replace("\x01", "\x01\x02").replace("'", "''")
        e = f"REPLACE({e}, {_ph_sql(idx)}, '{cs}')"
    return e


def compile_synonym_replace_sql(input_expr: str, mapping: Any, *, chunk_size: int = 200) -> str:
    norm_mapping: dict[str, str] = {}
    for k, v in (mapping or {}).items():
        if k and str(k).strip() and (nk := _norm_term(k)) and nk != _norm_term(nc := str(v)):
            norm_mapping[nk] = nc
    its = [(idx, v, c) for idx, (v, c) in enumerate(sorted(norm_mapping.items(), key=lambda x: -len(x[0]))) if v]
    if not its:
        return f"CAST({input_expr} AS VARCHAR)"
    cur = f"REPLACE({compile_nfkc_sql(input_expr)}, chr(1), chr(1) || chr(2))"
    step = max(1, int(chunk_size))
    for i in range(0, len(its), step):
        cur = f"(SELECT {_compile_match_chunk_expr(its[i : i + step])} FROM (SELECT {cur} AS __v))"  # noqa: S608
    for i in range(0, len(its), step):
        cur = f"(SELECT {_compile_unshield_chunk_expr(its[i : i + step])} FROM (SELECT {cur} AS __v))"  # noqa: S608
    return f"CAST(REPLACE({cur}, chr(1) || chr(2), chr(1)) AS VARCHAR)"


def _parse_variants(raw_vars: str, fallback_term: str) -> list[str]:
    sv = raw_vars.strip()
    if sv.startswith("[") and sv.endswith("]"):
        with suppress(Exception):
            if isinstance(parsed := json.loads(sv), list):
                return [str(v).strip() for v in parsed if str(v).strip()]
    return [v.strip() for v in sv.split(",") if v.strip()] if sv else [fallback_term]


def _validate_csv_path(file_path: str | Path) -> Path:
    p = validate_local_file_path(file_path, label="CSV file")
    if (ext := p.suffix.lower()) not in _ALLOWED_LIBRARY_EXTENSIONS:
        allowed = ", ".join(sorted(_ALLOWED_LIBRARY_EXTENSIONS))
        raise FuseProblemError(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed formats: {allowed}",
            code="UNSUPPORTED_FORMAT",
            remediation=f"Provide a supported delimited file ({allowed}).",
        )
    if p.stat().st_size == 0:
        raise FuseProblemError(
            status_code=422,
            detail=f"CSV file is empty: {p.name}",
            code="EMPTY_FILE",
            remediation="Provide a non-empty CSV file with at least a header and one row.",
        )
    return p


def _global_data_dir(data_dir: str) -> Path:
    if data_dir:
        return Path(data_dir)
    return Path(ap) / "FUSE" if (ap := os.environ.get("APPDATA")) else Path.home() / ".fuse"


def _register_test_engine_cleanup(project_store: Any, engine: Any) -> None:
    weakref.finalize(project_store, engine.dispose)
    engines: list[Any] | None = getattr(project_store, "_test_global_engines", None)
    if engines is None:
        engines = []
        project_store._test_global_engines = engines
        orig_close = getattr(project_store, "close", None)
        if callable(orig_close):

            def _close_with_global() -> None:
                try:
                    orig_close()
                finally:
                    for eng in engines:
                        with suppress(Exception):
                            eng.dispose()
                    engines.clear()

            project_store.close = _close_with_global
    engines.append(engine)


def _resolve_pytest_global_factory(project_store: Any, dd: str) -> Any:
    cache = getattr(project_store, "_test_global_cache", None) if project_store is not None else None
    if cache is not None and cache[0] == dd:
        return cache[1]
    if dd:
        b = _global_data_dir(dd)
        b.mkdir(parents=True, exist_ok=True)
        db_target: str | Path = b / "global_libraries.sqlite"
    else:
        db_target = ":memory:"
    e = create_sqlite_engine(db_target)
    init_db(e)
    fac = create_session_factory(e)
    if project_store is not None:
        project_store._test_global_cache = (dd, fac)
        _register_test_engine_cleanup(project_store, e)
    return fac


def _ensure_global_factory(dd: str) -> Any:
    global _G_FAC
    if _G_FAC is not None:
        return _G_FAC
    with _G_FAC_LOCK:
        if _G_FAC is None:
            b = _global_data_dir(dd)
            b.mkdir(parents=True, exist_ok=True)
            e = create_sqlite_engine(b / "global_libraries.sqlite")
            init_db(e)
            _G_FAC = create_session_factory(e)
        return _G_FAC


def resolve_library_export_path(destination_path: str | Path, project_store: Any) -> Path:
    try:
        return resolve_export_destination(destination_path, project_store, allowed_suffixes=(".csv",))
    except (ValueError, OSError) as exc:
        raise FuseProblemError(
            status_code=400,
            detail=str(exc),
            code="INVALID_EXPORT_PATH",
            remediation="Provide a valid destination path ending in .csv.",
        ) from exc


def _write_library_csv_atomic(dest: Path, csv_data: str) -> Path:
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(csv_data, encoding="utf-8", newline="")
        replace_atomic(tmp, dest)
        return dest
    except OSError as exc:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise FuseProblemError(
            status_code=400,
            detail=str(exc),
            code="INVALID_EXPORT_PATH",
            remediation="Provide a valid destination path ending in .csv.",
        ) from exc


def _canon_cat(cat: Any) -> Any:
    return "person_names" if cat == "given_names" else cat


class SynonymStore:
    def __init__(self, project_store: Any, global_session_factory: Any = None) -> None:
        self.project_store, f = project_store, global_session_factory
        dd = (os.environ.get("FUSED_DATA_DIR") or "").strip()
        if not f:
            f = (
                _resolve_pytest_global_factory(project_store, dd)
                if "PYTEST_CURRENT_TEST" in os.environ
                else _ensure_global_factory(dd)
            )
        self.global_session_factory = g = f or _G_FAC
        self._s = ("project", "global") if g else ("project",)
        self.last_export_count = 0

    @contextmanager
    def _get_session(self, scope: str = "project") -> Any:
        g = scope == "global" and self.global_session_factory
        with (self.global_session_factory if g else self.project_store.get_sqlite_session)() as s:
            yield s

    def _all(self, *scs: str, k: str = "") -> list[Synonym]:
        c, out = _canon_cat(k), list[Synonym]()
        if c in _SEEDS:
            with self._get_session("global") as s:
                has_seed = s.scalars(select(Synonym.id).where(Synonym.category == c).limit(1)).first() is not None
            if not has_seed:
                self.seed_default_libraries()
        cats = ("person_names", "given_names") if c == "person_names" else ((c,) if c else ())
        for sc in scs or self._s:
            with self._get_session(sc) as s:
                stmt = select(Synonym).where(Synonym.category.in_(cats)) if cats else select(Synonym)
                out.extend(s.scalars(stmt))
        return out

    def get_canonical_mapping(self, cat: str) -> dict[str, str]:
        globs = self._all("global", k=cat) if "global" in self._s else []
        projs = self._all("project", k=cat)
        proj_heads = {_norm_term(p.term) for p in projs if p.term}
        proj_terms = {_norm_term(v) for p in projs for v in (p.term, *(p.variants_json or ())) if v}
        proj_canons = {_norm_term(p.canonical) for p in projs if p.canonical}
        kept_globs = [
            g for g in globs if _norm_term(g.term) not in proj_heads and _norm_term(g.canonical) not in proj_terms
        ]
        raw = {
            nv: g.canonical
            for g in kept_globs
            for v in (g.term, *(g.variants_json or ()))
            if v and (nv := _norm_term(v)) and not (nv in proj_canons and nv != _norm_term(g.canonical))
        }
        raw.update({_norm_term(v): p.canonical for p in projs for v in (p.term, *(p.variants_json or ())) if v})
        d = {k: v for k, v in raw.items() if k and k != _norm_term(v)}
        return dict(sorted(d.items(), key=lambda kv: -len(kv[0])))

    @retriable_uow()
    def create_synonym(self, category: str, term: str, canonical: str, *a: Any, **kw: Any) -> Any:
        vs, sc = a[0] if a else kw.get("variants"), a[1] if a[1:] else kw.get("scope", "project")
        t, vlist = _norm_term(term), list(vs or [])
        with self._get_session(sc) as s:
            stmt = (
                sqlite_insert(Synonym)
                .values(id=_uuid7_str(), category=category, term=t, canonical=canonical, variants_json=vlist, scope=sc)
                .on_conflict_do_update(
                    index_elements=["category", "term", "scope"],
                    set_={"canonical": canonical, "variants_json": vlist, "updated_at": _utc_now()},
                )
            )
            s.execute(stmt)
            s.commit()
            s.expire_all()
            q = select(Synonym).filter_by(category=category, term=t, scope=sc)
            return s.scalars(q).first()

    def list_synonyms(self, category: Any = None, scope: Any = None, **kw: Any) -> Any:
        cc = _canon_cat(category)
        q, o, d = _norm_term(kw.get("search") or ""), kw.get("offset", 0), dict[Any, Synonym]()
        for i, e in enumerate(self._all(*((scope,) if scope else ()), k=category or "")):
            ec = _canon_cat(e.category)
            if cc in (None, ec) and scope in (None, e.scope):
                d.setdefault(i if scope else (ec, _norm_term(e.term)), e)
        rows = [
            e
            for e in d.values()
            if not q
            or q
            in _norm_term(
                f"{e.term}\0{e.canonical}\0{e.category}\0" + "\0".join(str(v) for v in (e.variants_json or ()))
            )
        ]
        u = sorted(rows, key=lambda x: (_canon_cat(x.category), _norm_term(x.term)))
        uncon = bool(kw.get("unconstrained_export", False))
        lim = None if uncon else kw.get("limit", 50)
        end = None if lim is None else o + lim
        return u[o:end], len(u)

    @retriable_uow()
    def delete_synonym(self, synonym_id: str) -> bool:
        for sc in self._s:
            with self._get_session(sc) as s:
                if (syn := s.scalars(select(Synonym).filter_by(id=synonym_id)).first()) is not None:
                    s.delete(syn)
                    s.commit()
                    return True
        return False

    def get_categories(self) -> list[str]:
        return sorted({e.category for e in self._all() if e.category})

    @retriable_uow()
    def seed_default_libraries(self) -> None:
        sd = resolve_resources_dir() / "libraries" / "seed"
        vals: list[dict[str, Any]] = []
        for cat, fn in _SEEDS.items():
            csv_rows: list[dict[str, str | None]] = []
            with suppress(OSError), (sd / fn).open(encoding="utf-8-sig", newline="") as f:
                csv_rows = list(csv.DictReader(f))
            for r in csv_rows:
                raw_t, c, v = ((r.get(x) or "").strip() for x in ("term", "canonical", "variants"))
                if (t := _norm_term(raw_t)) and c:
                    vals.append(
                        {
                            "id": _uuid7_str(),
                            "category": cat,
                            "term": t,
                            "canonical": c,
                            "variants_json": _parse_variants(v, t),
                            "scope": "global",
                        }
                    )
        if not vals:
            return
        with self._get_session("global") as s:
            for row_val in vals:
                stmt = (
                    sqlite_insert(Synonym)
                    .values(**row_val)
                    .on_conflict_do_nothing(index_elements=["category", "term", "scope"])
                )
                s.execute(stmt)
            s.commit()

    @staticmethod
    def _resolve_csv_delimiter(f: Any, suffix: str) -> str:
        if suffix.lower() not in {".tsv", ".tab"}:
            return ","
        pos = f.tell()
        first_line = f.readline()
        f.seek(pos)
        return "\t" if ("\t" in first_line or "," not in first_line) else ","

    @retriable_uow()
    def import_csv(self, file_path: str | Path, category: str = "general") -> int:
        p, imported = _validate_csv_path(file_path), 0
        sniffed = sniff_csv_charset(p)
        py_enc = "utf-8-sig" if sniffed.lower().startswith("utf-8") else sniffed
        with p.open(encoding=py_enc, errors="replace", newline="") as f, self._get_session(scope="project") as session:
            existing_map = {
                (s.category, _norm_term(s.term)): s
                for s in session.execute(select(Synonym).where(Synonym.scope == "project")).scalars()
            }
            delim = self._resolve_csv_delimiter(f, p.suffix)
            for raw_row in csv.DictReader(f, delimiter=delim):
                row = {
                    k.lstrip("\ufeff").strip().lower(): (v or "").strip() for k, v in raw_row.items() if k is not None
                }
                raw_term = (
                    row.get("term")
                    or row.get("key")
                    or row.get("raw")
                    or row.get("variant")
                    or row.get("synonym")
                    or ""
                )
                if not (term := _norm_term(raw_term)):
                    continue
                canonical = row.get("canonical") or row.get("replacement") or row.get("target") or raw_term.strip()
                variants, cat = _parse_variants(row.get("variants") or "", term), (row.get("category") or category)
                if existing := existing_map.get((cat, term)):
                    existing.canonical, existing.variants_json = canonical, variants
                else:
                    syn = Synonym(
                        id=_uuid7_str(),
                        category=cat,
                        term=term,
                        canonical=canonical,
                        variants_json=variants,
                        scope="project",
                    )
                    session.add(syn)
                    existing_map[(cat, term)] = syn
                imported += 1
            session.commit()
        return imported

    def export_library_to_csv(
        self,
        destination_path: str | Path | None = None,
        category: str | None = None,
        unconstrained_export: bool = True,
        **kw: Any,
    ) -> Path | str:
        lim = None if unconstrained_export else kw.get("limit", 50)
        items, _ = self.list_synonyms(category=category, limit=lim, unconstrained_export=unconstrained_export)
        if not items and not self.get_categories():
            self.seed_default_libraries()
            items, _ = self.list_synonyms(category=category, limit=lim, unconstrained_export=unconstrained_export)
        self.last_export_count = len(items)
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf, fieldnames=["category", "term", "canonical", "variants", "scope"], lineterminator="\n"
        )
        writer.writeheader()
        for item in items:
            writer.writerow(
                {
                    "category": _sanitize_formula(item.category),
                    "term": _sanitize_formula(item.term),
                    "canonical": _sanitize_formula(item.canonical),
                    "variants": json.dumps(item.variants_json or []),
                    "scope": _sanitize_formula(item.scope),
                }
            )
        csv_data = buf.getvalue()
        if destination_path is not None:
            return _write_library_csv_atomic(
                resolve_library_export_path(destination_path, self.project_store), csv_data
            )
        return csv_data
