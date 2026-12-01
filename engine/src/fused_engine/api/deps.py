"""FastAPI dependencies and shared cold-start-safe router utilities (P-15)."""

from __future__ import annotations

import contextlib
import os
import re
import secrets
import threading
import uuid
from typing import TYPE_CHECKING, Annotated, Any, cast

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from fused_engine.errors import FuseProblemError
from fused_engine.schemas import BlockingRule, FuseBaseModel, PagedResponse

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    from fused_engine.storage.models import ModelVersion
    from fused_engine.storage.store import ProjectStore

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
bearer_scheme = HTTPBearer(auto_error=False, scheme_name="BearerAuth", description="FUSE engine Bearer token authentication via FUSED_TOKEN")
_ACTIVE_STORE_LOCK = threading.RLock()
_ACTIVE_STORE: ProjectStore | None = None


def set_active_store(store: ProjectStore | None) -> None:
    global _ACTIVE_STORE
    with _ACTIVE_STORE_LOCK:
        _ACTIVE_STORE = store


def get_optional_store() -> ProjectStore | None:
    with _ACTIVE_STORE_LOCK:
        return _ACTIVE_STORE


def get_current_store() -> ProjectStore:
    if (store := get_optional_store()) is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="No project open")
    return store


def verify_token(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)] = None, authorization: Annotated[str | None, Header()] = None) -> bool:
    if not (expected := os.environ.get("FUSED_TOKEN")):
        return True
    tok = credentials.credentials.strip() if credentials else (authorization[7:].strip() if authorization and authorization.lower().startswith("bearer ") else None)
    try:
        ok = tok is not None and secrets.compare_digest(tok.encode("utf-8"), expected.encode("utf-8"))
    except (TypeError, UnicodeEncodeError):
        ok = False
    if not ok:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing authentication token", headers={"WWW-Authenticate": "Bearer"})
    return True


def prob(sc: int, code: str, detail: str, remediation: str, *, title: str | None = None) -> FuseProblemError:
    return FuseProblemError(status_code=sc, detail=detail, code=code, remediation=remediation, title=title)


def require_ident(val: str | None, label: str) -> str:
    if not val or not _IDENT_RE.fullmatch(val):
        raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_IDENTIFIER", f"Invalid {label} identifier: '{val}'", f"Ensure {label} contains only alphanumeric characters and underscores.")
    return val


def require_col(val: str | None, label: str = "column") -> str:
    if val is None or not val.strip() or len(val) > 256 or "\x00" in val:
        raise prob(status.HTTP_400_BAD_REQUEST, "INVALID_COLUMN_NAME", f"Invalid {label}: {val!r}", f"Provide a non-empty {label} name (<= 256 chars, no null bytes).")
    return val


def parse_config_models[M: FuseBaseModel](cfg: Mapping[str, Any], key: str, model_cls: type[M]) -> list[M]:
    raw_items = cfg.get(key)
    if not isinstance(raw_items, list):
        return []
    out: list[M] = []
    for raw in raw_items:
        with contextlib.suppress(Exception):
            out.append(raw if isinstance(raw, model_cls) else model_cls.model_validate(raw))
    return out


def read_config_models[M: FuseBaseModel](store: ProjectStore, key: str, model_cls: type[M]) -> list[M]:
    return parse_config_models(store.read_config(), key, model_cls)


def _parse_blocking_dict(r: Mapping[str, Any], idx: int) -> BlockingRule:
    raw_arr = r.get("arrays_to_explode")
    arr = [str(x) for x in raw_arr if x] if isinstance(raw_arr, (list, tuple)) else None
    return BlockingRule(
        id=str(r.get("id") or f"rule_{idx}"), rule_sql=str(r.get("rule_sql") or r.get("sql") or r.get("blocking_rule", "")), description=str(r.get("description", "")), enabled=bool(r.get("enabled", True)), arrays_to_explode=arr
    )


def parse_blocking_rules(cfg: Mapping[str, Any]) -> list[BlockingRule]:
    rules_data = cfg.get("blocking", [])
    if not isinstance(rules_data, (list, tuple)):
        return []
    rules: list[BlockingRule] = []
    for idx, r in enumerate(rules_data, start=1):
        with contextlib.suppress(Exception):
            if isinstance(r, BlockingRule):
                rules.append(r)
            elif isinstance(r, str):
                rules.append(BlockingRule(id=f"rule_{idx}", rule_sql=r))
            elif isinstance(r, dict):
                rules.append(_parse_blocking_dict(r, idx))
    return rules


def save_config_models(store: ProjectStore, key: str, items: Sequence[FuseBaseModel]) -> None:
    cfg = store.read_config()
    cfg[key] = [x.model_dump(mode="json") for x in items]
    store.write_config(cfg)


def paginate_stmt[T](session: Any, q: Any, cq: Any, offset: int, limit: int, mapper: Callable[[Any], T]) -> PagedResponse[T]:
    total = int(session.scalar(cq) or 0)
    rows = [mapper(item) for item in session.execute(q.offset(offset).limit(limit)).scalars()]
    return PagedResponse[T](rows=rows, total=total, next_offset=offset + len(rows) if offset + len(rows) < total else None)


def _latest_ver_dir_files(files_with_base: list[tuple[Path, Path]], ver_key: Callable[[Path], tuple[int, int, str]]) -> list[Path]:
    if not files_with_base:
        return []
    by_dir: dict[Path, list[Path]] = {}
    for base, f in files_with_base:
        rel = f.relative_to(base)
        vdir = base / rel.parts[0] if len(rel.parts) > 1 or ver_key(f)[0] else base
        by_dir.setdefault(vdir, []).append(f)
    best_dir = max(by_dir, key=lambda d: (ver_key(d), str(d)))
    return by_dir[best_dir]


def find_scored_parquets(store: ProjectStore, model_version: str | None = None, *, fallback_any: bool = True) -> list[Path]:
    pdir = store.project_dir / "pairs"
    if store.in_memory or not pdir.is_dir():
        return []
    from fused_engine.sqlutil import is_valid_parquet
    from fused_engine.storage.models import canonical_model_version_id
    from fused_engine.storage.store import _scored_bases, _ver_key

    ah = store.read_config().get("active_blocking_hash")
    found_pairs = [(b, f) for b in _scored_bases(pdir, ah) for f in sorted(b.glob("**/*.parquet")) if is_valid_parquet(f)]
    if not found_pairs:
        return []
    if not model_version:
        return _latest_ver_dir_files(found_pairs, _ver_key)
    v_tag = model_version if model_version.startswith("v") else f"v{model_version}"
    tags = {v_tag, canonical_model_version_id(model_version)}
    if (digits := model_version.removeprefix("v")).isascii() and digits.isdigit():
        tags.update({f"v{int(digits):04d}", f"scored_v{int(digits):04d}", f"v{int(digits)}", f"scored_v{int(digits)}"})
    scoped = [(b, f) for b, f in found_pairs if any(t in f.relative_to(b).parts or f.stem == t or f.stem.endswith(f"_{t}") for t in tags)]
    return _latest_ver_dir_files(scoped, _ver_key) if scoped else (_latest_ver_dir_files(found_pairs, _ver_key) if fallback_any else [])


def find_pool_parquets(store: ProjectStore, model_version: str | None = None, *, fallback_any: bool = True) -> list[Path]:
    pdir = store.project_dir / "pairs"
    if store.in_memory or not pdir.is_dir():
        return []
    from fused_engine.sqlutil import is_valid_parquet
    from fused_engine.storage.models import canonical_model_version_id
    from fused_engine.storage.store import _ver_key

    ah = str(store.read_config().get("active_blocking_hash") or "")
    bases = [pdir / ah / "pool"] if ah and (pdir / ah / "pool").is_dir() else [pdir / "pool", *(s / "pool" for s in sorted(pdir.iterdir()) if s.is_dir() and s.name != "pool")]
    found = [f for b in bases if b.is_dir() for f in sorted(b.glob("**/*.parquet")) if is_valid_parquet(f)]
    if not found:
        return []
    if not model_version:
        return [max(found, key=lambda f: (_ver_key(f), str(f)))]
    v_tag = model_version if model_version.startswith("v") else f"v{model_version}"
    forms = {v_tag, canonical_model_version_id(model_version)}
    if (digits := model_version.removeprefix("v")).isascii() and digits.isdigit():
        forms.update({f"v{int(digits):04d}", f"v{int(digits)}"})
    stems = forms | {f"review_pool_{v}" for v in forms} | {f"pool_{v}" for v in forms}
    scoped = [f for f in found if f.stem in stems or any(p in forms for p in f.parent.parts)]
    return scoped if scoped else ([max(found, key=lambda f: (_ver_key(f), str(f)))] if fallback_any else [])


def _parquet_relation_sql(files: Sequence[Path]) -> str:
    from fused_engine.sqlutil import sql_str

    return f"read_parquet([{', '.join(sql_str(p.resolve()) for p in files)}], union_by_name=true)"


def _find_versioned_scored_table(con: Any, model_version: str) -> str | None:
    from fused_engine.sqlutil import escape_identifier, table_exists
    from fused_engine.storage.models import canonical_model_version_id

    v_tag = model_version if model_version.startswith("v") else f"v{model_version}"
    candidates = [f"scored_{v_tag}", f"scored_{canonical_model_version_id(model_version)}"]
    if (digits := model_version.removeprefix("v")).isascii() and digits.isdigit():
        candidates.extend([f"v{int(digits):04d}", f"scored_v{int(digits):04d}", f"v{int(digits)}", f"scored_v{int(digits)}"])
    for cand in dict.fromkeys(candidates):
        if table_exists(con, cand):
            return escape_identifier(cand)
    return None


def _has_other_scored_data(con: Any, store: ProjectStore) -> bool:
    if find_scored_parquets(store, None, fallback_any=True):
        return True
    return bool(con.execute("SELECT 1 FROM information_schema.tables WHERE table_schema = 'main' AND regexp_matches(table_name, '^scored_v[0-9]+$') LIMIT 1").fetchone())


def _find_model_scoped_source(con: Any, store: ProjectStore, model_version: str, *, fallback_any: bool, include_pool: bool) -> tuple[bool, str | None]:
    if (tbl_sql := _find_versioned_scored_table(con, model_version)) is not None:
        return True, tbl_sql
    if include_pool and (pool_files := find_pool_parquets(store, model_version, fallback_any=fallback_any)):
        return True, _parquet_relation_sql(pool_files)
    if not fallback_any and _has_other_scored_data(con, store):
        return True, None
    return False, None


def find_scored_source(store: ProjectStore, model_version: str | None = None, *, fallback_any: bool = True, include_pool: bool = False) -> str | None:
    from fused_engine.sqlutil import table_exists

    if target_files := find_scored_parquets(store, model_version, fallback_any=fallback_any):
        return _parquet_relation_sql(target_files)
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        if model_version:
            handled, scoped_src = _find_model_scoped_source(con, store, model_version, fallback_any=fallback_any, include_pool=include_pool)
            if handled:
                return scoped_src
        if table_exists(con, "scored_pairs"):
            return '"scored_pairs"'
        if include_pool:
            if pool_files := find_pool_parquets(store, model_version, fallback_any=fallback_any):
                return _parquet_relation_sql(pool_files)
            if fallback_any and table_exists(con, "review_pool"):
                return '"review_pool"'
        return None


def lookup_model_version(session: Any, model_version: str) -> ModelVersion | None:
    from fused_engine.cluster.runner import _model_version_variants
    from fused_engine.storage.models import ModelVersion

    return next((mv for ver in _model_version_variants(model_version) if (mv := session.get(ModelVersion, ver)) is not None), None)


def get_model_version(session: Any, model_version: str | None) -> ModelVersion | None:
    from sqlalchemy import select

    from fused_engine.storage.models import ModelVersion

    if model_version:
        if (mv := lookup_model_version(session, model_version)) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Model version '{model_version}' not found")
        return mv
    return cast("ModelVersion | None", session.scalar(select(ModelVersion).where(ModelVersion.applied.is_(True))) or session.scalar(select(ModelVersion).order_by(ModelVersion.created_at.desc())))


@contextlib.contextmanager
def mount_scored_table(con: Any, store: ProjectStore, mv_version: str | None, *, fallback_any: bool | None = None, include_pool: bool = False) -> Iterator[tuple[str | None, str | None]]:
    from fused_engine.sqlutil import drop_rel, escape_identifier, project_select_sql

    fb = (mv_version is None) if fallback_any is None else fallback_any
    if (scored_src := find_scored_source(store, mv_version, fallback_any=fb, include_pool=include_pool)) is None:
        yield None, None
        return
    if scored_src.lstrip().lower().startswith("read_parquet"):
        tmp = f"_fuse_scored_{uuid.uuid4().hex[:8]}"
        con.execute(f"CREATE OR REPLACE TEMP VIEW {escape_identifier(tmp)} AS {project_select_sql(con, scored_src, is_table=False)}")
        try:
            yield tmp, scored_src
        finally:
            drop_rel(con, tmp)
    else:
        yield scored_src.strip('"'), scored_src


def reconcile_link_type(settings_dict: Mapping[str, Any], cfg: Mapping[str, Any], num_tables: int) -> str:
    from fused_engine.sqlutil import normalize_link_mode, resolve_link_type

    stored_lt = settings_dict.get("link_type")
    if num_tables >= 2 and normalize_link_mode(stored_lt) in ("dedupe", "dedupe_only"):
        return resolve_link_type(dict(cfg), num_tables)
    return resolve_link_type({"link_mode": stored_lt or cfg.get("link_mode", "dedupe_only")}, num_tables)


def count_decided_labels(session: Any) -> int:
    from sqlalchemy import func, select, text

    from fused_engine.storage.models import Label

    with contextlib.suppress(Exception):
        return int(session.scalar(text("SELECT COUNT(*) FROM labels_current WHERE clerical_match_score IS NOT NULL")) or 0)
    return int(session.scalar(select(func.count(Label.id)).where(Label.clerical_match_score.is_not(None))) or 0)


def preferred_uid_from_cfg(cfg: Mapping[str, Any]) -> str | None:
    top = str(cfg.get("unique_id_column_name") or "").strip()
    if top and top != "unique_id":
        return top
    uids = {str(s["unique_id_col"]).strip() for s in (cfg.get("sources") or ()) if isinstance(s, dict) and s.get("unique_id_col") and str(s["unique_id_col"]).strip()}
    return (next(iter(uids)) if len(uids) == 1 else None) or (top or None)


def _validate_export_path_syntax(raw_dest: str, allowed_suffixes: tuple[str, ...]) -> Path:
    from pathlib import Path

    dest_str = raw_dest.strip()
    if not dest_str or "\x00" in dest_str:
        raise ValueError("Destination path cannot be empty or contain null bytes.")
    p = Path(dest_str)
    if ".." in p.parts or (bool(p.drive) and not p.is_absolute()):
        raise ValueError("Path traversal or drive-relative paths are not allowed in destination path.")
    if p.suffix.lower() not in allowed_suffixes:
        raise ValueError(f"Destination path '{dest_str}' must end with {' or '.join(allowed_suffixes)}.")
    return p


def _resolve_in_project_export_dest(p: Path, store: ProjectStore) -> Path:
    from fused_engine.export import resolve_export_destination

    proj_dir = store.project_dir.resolve()
    exp_dir = (store.project_dir / "exports").resolve()
    if p.is_absolute():
        res = resolve_export_destination(p, None)
        if res.is_relative_to(proj_dir) and not res.is_relative_to(exp_dir):
            raise ValueError("In-project exports must be saved inside the project exports/ directory.")
        return res
    cand = (exp_dir / p).resolve()
    if not cand.is_relative_to(exp_dir):
        raise ValueError("Relative destination path must remain inside exports/.")
    return resolve_export_destination(cand, None)


def write_safe_text_export(raw_dest: str, allowed_suffixes: tuple[str, ...], content: str, store: ProjectStore, *, error_code: str = "INVALID_EXPORT_DESTINATION") -> Path:
    from fused_engine.export import resolve_export_destination
    from fused_engine.sqlutil import replace_atomic

    try:
        p = _validate_export_path_syntax(raw_dest, allowed_suffixes)
        has_proj = hasattr(store, "project_dir") and not getattr(store, "in_memory", False)
        dest = _resolve_in_project_export_dest(p, store) if has_proj else resolve_export_destination(p, None)
        tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(content, encoding="utf-8")
            replace_atomic(tmp, dest)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
    except (ValueError, OSError) as exc:
        raise prob(status.HTTP_422_UNPROCESSABLE_CONTENT, error_code, str(exc), "Provide a valid writable export destination path and file extension.") from exc
    return dest


def fetch_records_by_uids(  # noqa: C901  # ponytail: split when next touched
    con: Any, input_tables: dict[str, str], uids: Sequence[Any], *, skip_internal_cols: bool = False, cfg: Mapping[str, Any] | None = None
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]], str]:
    from fused_engine.sqlutil import canonical_source_name, describe_cols, escape_identifier, resolve_source_column_mapping, resolve_unique_id_col

    by_key, by_uid, fallback_ucol = dict[tuple[str, str], dict[str, Any]](), dict[str, dict[str, Any]](), "unique_id"
    clean_uids = [str(u) for u in uids if str(u).strip() and str(u) != "None"]
    if not input_tables or not clean_uids:
        return by_key, by_uid, fallback_ucol
    eff_cfg: Mapping[str, Any] = cfg if cfg is not None else {}
    if cfg is None and (store := get_optional_store()) is not None:
        with contextlib.suppress(Exception):
            eff_cfg = store.read_config()
    srcs = [s for s in (eff_cfg.get("sources") or []) if isinstance(s, dict)]
    src_entries: dict[str, dict[str, Any]] = {str(s["name"]).strip().lower(): s for s in srcs if s.get("name") and str(s["name"]).strip()}
    for s in srcs:
        for raw_k in (s.get("name"), s.get("alias")):
            if raw_k and (kl := str(raw_k).strip().lower()):
                src_entries.setdefault(kl, s)
                if ck := canonical_source_name(kl):
                    src_entries.setdefault(ck, s)
    top_ucol = str(eff_cfg.get("unique_id_column_name") or "").strip() or None
    for alias, tbl_name in input_tables.items():
        canon = canonical_source_name(alias)
        with contextlib.suppress(Exception):
            raw_cols = describe_cols(con, tbl_name)
            col_map = {c.lower(): c for c in raw_cols}
            al, tl = alias.lower(), tbl_name.lower()
            s_entry = src_entries.get(al) or src_entries.get(canonical_source_name(al)) or src_entries.get(tl) or src_entries.get(canonical_source_name(tl)) or {}
            raw_u = str(s_entry.get("unique_id_col") or top_ucol or "").strip() or None
            u_col: str | None = None
            if raw_u:
                s_name = str(s_entry.get("name") or canon)
                mapped_u = resolve_source_column_mapping(srcs, s_name, s_entry.get("columns") or [raw_u]).get(raw_u, raw_u)
                for cand in dict.fromkeys((mapped_u, raw_u)):
                    if (hit := cand if cand in raw_cols else col_map.get(cand.lower())) is not None:
                        u_col = hit
                        break
            u_col = u_col or resolve_unique_id_col(con, tbl_name, cfg=eff_cfg, source_name=str(s_entry.get("name") or alias))
            cols = [c for c in raw_cols if not (skip_internal_cols and c.startswith("__") and c != u_col)]
            if not cols:
                continue
            if u_col not in cols:
                continue
            if fallback_ucol == "unique_id":
                fallback_ucol = u_col
            proj = ", ".join(f"_src.{escape_identifier(c)}" for c in cols)
            sql = f"WITH __fuse_uid_set(__fuse_uid) AS (SELECT DISTINCT UNNEST(?::VARCHAR[])) SELECT {proj} FROM {escape_identifier(tbl_name)} AS _src JOIN __fuse_uid_set ON CAST(_src.{escape_identifier(u_col)} AS VARCHAR) = __fuse_uid_set.__fuse_uid"
            for d in con.execute(sql, [clean_uids]).to_arrow_table().to_pylist():
                raw_u = d.get(u_col)
                if raw_u is None:
                    continue
                uv = str(raw_u)
                by_key[(alias, uv)] = by_key[(canon, uv)] = by_key[(tbl_name, uv)] = d
                by_uid.setdefault(uv, d)
                by_uid.setdefault(f"{canon}:{uv}", d)
    return by_key, by_uid, fallback_ucol


def mark_seed_dependents_stale(store: ProjectStore, new_seed: int, *, clear_caches: bool = True) -> None:
    from fused_engine.cache import invalidate_cache_sync

    with contextlib.suppress(Exception):
        store.invalidate_downstream_stages("comparisons", reason=f"Random seed changed to {new_seed}")
    if clear_caches:
        invalidate_cache_sync("profile")
        invalidate_cache_sync("charts")


def persist_project_seed(store: ProjectStore, seed: int) -> bool:
    from fused_engine.cache import invalidate_cache_sync
    from fused_engine.sqlutil import resolve_project_seed

    new_seed = int(seed)
    with store._lock:
        cfg = store.read_config()
        changed = new_seed != resolve_project_seed(cfg)
        cfg["seed"] = new_seed
        store.write_config(cfg)
        if changed:
            mark_seed_dependents_stale(store, new_seed, clear_caches=False)
    if changed:
        invalidate_cache_sync("profile")
        invalidate_cache_sync("charts")
    return changed
