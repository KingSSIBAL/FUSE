"""Versioned scored-pair and review-pool Parquet discovery helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fused_engine.sqlutil import escape_identifier, is_valid_parquet, sql_str, table_exists
from fused_engine.storage.models import version_variants

if TYPE_CHECKING:
    from pathlib import Path


def _ver_key(path: Path) -> tuple[int, int, str]:
    s = path.stem if path.suffix == ".parquet" else path.name
    v = (
        s[1:]
        if s.startswith("v") and s[1:].isascii() and s[1:].isdigit()
        else (r if "_v" in s and (r := s.rsplit("_v", 1)[1]).isascii() and r.isdigit() else "")
    )
    return (1, int(v), s) if v else (0, 0, s)


def _valid_pqs(d: Path) -> list[Path]:
    return [p for p in d.glob("*.parquet") if p.is_file() and is_valid_parquet(p)]


def _scored_bases(pdir: Path, ah: Any) -> list[Path]:
    if isinstance(ah, str) and (clean := ah.strip()):
        asc = pdir / clean / "scored"
        return [asc] if asc.is_dir() else []
    return [
        b
        for b in (pdir / "scored", *(s / "scored" for s in pdir.iterdir() if s.is_dir() and s.name != "scored"))
        if b.is_dir()
    ]


def _pool_bases(pdir: Path, ah: Any) -> list[Path]:
    if isinstance(ah, str) and (clean := ah.strip()):
        ap = pdir / clean / "pool"
        return [ap] if ap.is_dir() else []
    return [
        b
        for b in (pdir / "pool", *(s / "pool" for s in sorted(pdir.iterdir()) if s.is_dir() and s.name != "pool"))
        if b.is_dir()
    ]


def _latest_scored_dir_files(files_with_base: list[tuple[Path, Path]]) -> list[Path]:
    if not files_with_base:
        return []
    by_dir: dict[Path, list[Path]] = {}
    for base, f in files_with_base:
        rel = f.relative_to(base)
        vdir = base / rel.parts[0] if len(rel.parts) > 1 or _ver_key(f)[0] else base
        by_dir.setdefault(vdir, []).append(f)
    return by_dir[max(by_dir, key=lambda d: (_ver_key(d), str(d)))]


def scored_version_tags(model_version: str) -> list[str]:
    return list(dict.fromkeys(v if v.startswith("v") else f"v{v}" for v in version_variants(model_version)))


def find_scored_parquets(store: Any, model_version: str | None = None, *, fallback_any: bool = True) -> list[Path]:
    if (
        getattr(store, "in_memory", True)
        or not hasattr(store, "project_dir")
        or not (pdir := store.project_dir / "pairs").is_dir()
    ):
        return []
    ah = store.read_config().get("active_blocking_hash")
    found_pairs = [
        (b, f)
        for b in _scored_bases(pdir, ah)
        for f in sorted(b.glob("**/*.parquet"))
        if f.is_file() and is_valid_parquet(f)
    ]
    if not found_pairs:
        return []
    if not model_version:
        return _latest_scored_dir_files(found_pairs)
    forms = scored_version_tags(model_version)
    tags = set(forms) | {f"scored_{f}" for f in forms}
    scoped = [
        (b, f)
        for b, f in found_pairs
        if any(t in f.relative_to(b).parts or f.stem == t or f.stem.endswith(f"_{t}") for t in tags)
    ]
    return (
        _latest_scored_dir_files(scoped) if scoped else (_latest_scored_dir_files(found_pairs) if fallback_any else [])
    )


def find_pool_parquets(store: Any, model_version: str | None = None, *, fallback_any: bool = True) -> list[Path]:
    if (
        getattr(store, "in_memory", True)
        or not hasattr(store, "project_dir")
        or not (pdir := store.project_dir / "pairs").is_dir()
    ):
        return []
    ah = store.read_config().get("active_blocking_hash")
    found = [
        f for b in _pool_bases(pdir, ah) for f in sorted(b.glob("**/*.parquet")) if f.is_file() and is_valid_parquet(f)
    ]
    if not found:
        return []
    if not model_version:
        return [max(found, key=lambda f: (_ver_key(f), str(f)))]
    forms = set(scored_version_tags(model_version))
    stems = forms | {f"review_pool_{v}" for v in forms} | {f"pool_{v}" for v in forms}
    scoped = [f for f in found if f.stem in stems or any(p in forms for p in f.parent.parts)]
    return scoped if scoped else ([max(found, key=lambda f: (_ver_key(f), str(f)))] if fallback_any else [])


def _is_duckdb_view(con: Any, name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM duckdb_views() WHERE schema_name = 'main' AND view_name = ? LIMIT 1", [name]
    ).fetchone()
    return row is not None


def _allow_duckdb_scored_fallback(con: Any, store: Any, table_name: str) -> bool:
    if getattr(store, "in_memory", True):
        return True
    ah = str((store.read_config() or {}).get("active_blocking_hash") or "").strip()
    if not ah:
        return True
    # Only reject stale Parquet-backed views when active_blocking_hash has no Parquets; keep direct base tables.
    return not _is_duckdb_view(con, table_name)


def _parquet_list_sql(paths: list[Path]) -> str:
    return f"read_parquet([{', '.join(sql_str(p.resolve()) for p in paths)}], union_by_name=true)"


def _find_model_scoped_source_for_con(
    con: Any, store: Any, model_version: str, *, fallback_any: bool, include_pool: bool
) -> tuple[bool, str | None]:
    forms = scored_version_tags(model_version)
    if hit := next(
        (
            c
            for c in dict.fromkeys([*(f"scored_{f}" for f in forms), *forms])
            if table_exists(con, c) and _allow_duckdb_scored_fallback(con, store, c)
        ),
        None,
    ):
        return True, escape_identifier(hit)
    if include_pool and (pool_files := find_pool_parquets(store, model_version, fallback_any=fallback_any)):
        return True, _parquet_list_sql(pool_files)
    has_other = bool(find_scored_parquets(store, None, fallback_any=True)) or bool(
        con.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_schema = 'main' AND regexp_matches(table_name, '^scored_v[0-9]+$') LIMIT 1"
        ).fetchone()
    )
    if not fallback_any and has_other:
        return True, None
    return False, None


def find_scored_source_for_con(
    con: Any, store: Any, model_version: str | None = None, *, fallback_any: bool = True, include_pool: bool = False
) -> str | None:
    if target_files := find_scored_parquets(store, model_version, fallback_any=fallback_any):
        return _parquet_list_sql(target_files)
    if model_version:
        handled, scoped = _find_model_scoped_source_for_con(
            con, store, model_version, fallback_any=fallback_any, include_pool=include_pool
        )
        if handled:
            return scoped
    if table_exists(con, "scored_pairs") and _allow_duckdb_scored_fallback(con, store, "scored_pairs"):
        return '"scored_pairs"'
    if include_pool:
        if pool_files := find_pool_parquets(store, model_version, fallback_any=fallback_any):
            return _parquet_list_sql(pool_files)
        if (
            fallback_any
            and table_exists(con, "review_pool")
            and _allow_duckdb_scored_fallback(con, store, "review_pool")
        ):
            return '"review_pool"'
    return None
