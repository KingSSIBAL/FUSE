"""Delta source staging backed by ParquetBackupStage for atomic incremental matching (F-026)."""

from __future__ import annotations

import contextlib
import re
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from fused_engine.ingest import _validate_source_file, get_effective_sources_dir, open_source_sql
from fused_engine.libraries import SynonymStore
from fused_engine.normalize import materialize_source_norm
from fused_engine.profile import invalidate_profile_cache
from fused_engine.schemas import MacroDefinition
from fused_engine.sqlutil import (
    canonical_source_name,
    describe_cols,
    drop_rel,
    escape_identifier,
    invalidate_tf_cache,
    project_select_sql,
    resolve_unique_id_col,
    table_exists,
)
from fused_engine.storage.parquet_backup import ParquetBackupStage

if TYPE_CHECKING:
    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.store import ProjectStore


def _pkg_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("fused_engine.api.routers.outputs_export")
    return getattr(pkg, name, default) if pkg is not None else default


@contextlib.contextmanager
def open_delta_relation(con: DuckCon, store: ProjectStore, file_path: str | None) -> Any:
    if not file_path:
        raise FileNotFoundError("Incremental delta file_path is required when source table is absent")
    raw_p = Path(file_path)
    cand_paths = [
        raw_p,
        *(
            [store.project_dir / raw_p, store.sources_dir / raw_p.name]
            if not store.in_memory and not raw_p.is_absolute()
            else []
        ),
    ]
    resolved = _validate_source_file(str(next((p for p in cand_paths if p.exists()), raw_p)))
    with open_source_sql(con, resolved, store) as (_, read_sql):
        yield con.sql(project_select_sql(con, read_sql, is_table=False))


def _coerce_pa_col(vals: list[Any]) -> list[Any]:
    types = {type(v) for v in vals if v is not None}
    if len(types) > 1 and not types <= {int, float}:
        return [None if v is None else str(v) for v in vals]
    return vals


class DeltaSourceSession:
    """Stages incremental source deltas with DuckDB view rollback and ParquetBackupStage disk recovery."""

    def __init__(
        self, store: ProjectStore, source_name: str, uid_col: str, file_path: str, col_types: list[tuple[str, str]]
    ) -> None:
        self.store = store
        self.source_name = source_name
        self.tbl = f"src_{source_name}"
        self.uid_col = uid_col
        self.file_path = file_path
        self.tok = uuid.uuid4().hex[:8]
        self._pq_backup = ParquetBackupStage(tok=self.tok)
        self.delta_stg = f"_fused_inc_src_delta_{self.tok}"
        self.bak_tbl = f"_fused_inc_src_bak_{self.tok}"
        self.bak_view = f"_fused_inc_src_bakv_{self.tok}"
        self.bak_ref: str | None = None
        self.orig_view_sql: str | None = None
        self.orig_cfg: dict[str, Any] = store.read_config()
        self.orig_counts: dict[str, int | None] = {k: store.get_table_count(k) for k in (source_name, self.tbl)}
        has_uid = "unique_id" in {c.lower() for c, _ in col_types}
        self.stage_cols = list(col_types) if has_uid else [*col_types, ("unique_id", "VARCHAR")]
        self.d_uid = uid_col if uid_col in {c for c, _ in self.stage_cols} else "unique_id"
        self.target_pq: Path | None = None
        self.cfg_written = False
        self.prev_source_entry: dict[str, Any] | None = None
        self.committed = False
        self.has_delta = False

    def snapshot(self, con: DuckCon) -> None:
        v_row = con.execute(
            "SELECT sql FROM duckdb_views() WHERE schema_name = 'main' AND view_name = ?", [self.tbl]
        ).fetchone()
        if v_row and v_row[0]:
            self.orig_view_sql = str(v_row[0])
            if m := re.search(r"\bAS\b\s*", self.orig_view_sql.strip().rstrip(";"), re.IGNORECASE):
                con.execute(
                    f"CREATE OR REPLACE VIEW {escape_identifier(self.bak_view)} AS {self.orig_view_sql.strip().rstrip(';')[m.end() :].strip()}"
                )
                self.bak_ref = self.bak_view
        elif (
            t_row := con.execute(
                "SELECT COUNT(*) FROM duckdb_tables() WHERE schema_name = 'main' AND table_name = ?", [self.tbl]
            ).fetchone()
        ) and int(t_row[0]) > 0:
            con.execute(f"ALTER TABLE {escape_identifier(self.tbl)} RENAME TO {escape_identifier(self.bak_tbl)}")
            con.execute(
                f"CREATE OR REPLACE VIEW {escape_identifier(self.tbl)} AS {project_select_sql(con, self.bak_tbl)}"
            )
            self.bak_ref = self.bak_tbl
        if not getattr(self.store, "in_memory", True):
            s_dir = get_effective_sources_dir(self.store)
            safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", self.source_name)
            cand_src = s_dir / f"src_{safe_stem}.parquet"
            cand_plain = s_dir / f"{safe_stem}.parquet"
            self.target_pq = cand_src if cand_src.is_file() and not cand_plain.is_file() else cand_plain

    def _combined_sql(self, con: DuckCon) -> str:
        q_delta = escape_identifier(self.delta_stg)
        q_duid = escape_identifier(self.d_uid)
        d_cols = ", ".join(escape_identifier(c) for c in describe_cols(con, self.delta_stg))
        dedup = f"SELECT {d_cols} FROM {q_delta} QUALIFY row_number() OVER (PARTITION BY CAST({q_duid} AS VARCHAR) ORDER BY rowid DESC) = 1"  # noqa: S608
        if not self.bak_ref:
            return dedup
        bak_cols = ", ".join(f"b.{escape_identifier(c)}" for c in describe_cols(con, self.bak_ref))
        bak_uid = resolve_unique_id_col(con, self.bak_ref, cfg=self.orig_cfg, source_name=self.source_name)
        q_buid = escape_identifier(bak_uid)
        return f"WITH dedup_delta AS ({dedup}) SELECT {bak_cols} FROM {escape_identifier(self.bak_ref)} b ANTI JOIN dedup_delta d ON CAST(b.{q_buid} AS VARCHAR) = CAST(d.{q_duid} AS VARCHAR) UNION ALL BY NAME SELECT {d_cols} FROM dedup_delta"  # noqa: S608

    def append_chunk(self, con: DuckCon, chunk_records: Sequence[Mapping[str, Any]]) -> None:
        if not chunk_records:
            return
        av = f"_fused_inc_src_av_{self.tok}"
        pa_tbl = pa.Table.from_pydict(
            {c: _coerce_pa_col([r.get(c) for r in chunk_records]) for c, _ in self.stage_cols}
        )
        con.register(av, pa_tbl)
        try:
            projs = ", ".join(
                f"TRY_CAST({escape_identifier(c)} AS {t}) AS {escape_identifier(c)}" for c, t in self.stage_cols
            )
            if not self.has_delta:
                con.execute(
                    f"CREATE OR REPLACE TABLE {escape_identifier(self.delta_stg)} AS SELECT {projs} FROM {escape_identifier(av)}"  # noqa: S608
                )
                self.has_delta = True
            else:
                con.execute(
                    f"INSERT INTO {escape_identifier(self.delta_stg)} BY NAME SELECT {projs} FROM {escape_identifier(av)}"  # noqa: S608
                )
        finally:
            with contextlib.suppress(Exception):
                con.unregister(av)
        con.execute(f"CREATE OR REPLACE VIEW {escape_identifier(self.tbl)} AS {self._combined_sql(con)}")

    def _find_source_idx(self, sources: Sequence[Any], canon_src: str) -> int | None:
        idx = next(
            (
                i
                for i, s in enumerate(sources)
                if isinstance(s, Mapping) and str(s.get("name") or "") == self.source_name
            ),
            None,
        )
        if idx is None:
            idx = next(
                (
                    i
                    for i, s in enumerate(sources)
                    if isinstance(s, Mapping) and canonical_source_name(str(s.get("name") or "")) == canon_src
                ),
                None,
            )
        return idx

    def _update_cfg_sources(self, con: DuckCon, pq_target: Path, rows: int) -> None:
        schema = {str(r[0]): str(r[1]) for r in con.execute(f"DESCRIBE {escape_identifier(self.tbl)}").fetchall()}
        cols = list(schema)
        in_mem = getattr(self.store, "in_memory", True)
        rel_pq = str(
            pq_target.relative_to(self.store.project_dir)
            if not in_mem and pq_target.is_relative_to(self.store.project_dir)
            else pq_target
        ).replace("\\", "/")
        canon_src = canonical_source_name(self.source_name)
        now_iso = datetime.now(UTC).isoformat()

        def _apply_source(cfg: dict[str, Any]) -> None:
            sources = [dict(s) if isinstance(s, Mapping) else s for s in (cfg.get("sources") or ())]
            idx = self._find_source_idx(sources, canon_src)
            self.prev_source_entry = dict(sources[idx]) if idx is not None else None
            base = (
                dict(sources[idx])
                if idx is not None
                else {
                    "name": self.source_name,
                    "file_path": self.file_path,
                    "unique_id_col": self.d_uid,
                    "incremental_delta": True,
                }
            )
            entry = {
                **base,
                "parquet_path": rel_pq,
                "row_count": rows,
                "column_count": len(cols),
                "columns": cols,
                "schema": schema,
                "ingested_at": now_iso,
                "status": "ready",
            }
            if not entry.get("unique_id_col"):
                entry["unique_id_col"] = self.d_uid
            if idx is not None:
                sources[idx] = entry
            else:
                sources.append(entry)
            cfg["sources"] = sources

        self.store.update_config(_apply_source)
        self.cfg_written = True
        self.store.update_table_count(self.source_name, rows)
        self.store.update_table_count(self.tbl, rows)

    def _sync_norm_and_caches(self, con: DuckCon) -> None:
        inv_profile = _pkg_attr("invalidate_profile_cache", invalidate_profile_cache)
        inv_profile(con, self.source_name, project_store=self.store)
        inv_profile(con, self.tbl, project_store=self.store)
        in_mem = getattr(self.store, "in_memory", True)
        invalidate_tf_cache(con, None if in_mem else getattr(self.store, "cache_dir", None))
        norm_tbl = f"norm_{self.source_name}"
        raw_macros = self.store.read_config().get("macros")
        if isinstance(raw_macros, list) and raw_macros:
            try:
                macros = [MacroDefinition.model_validate(m) for m in raw_macros]
                materialize_source_norm(self.store, con, self.source_name, macros, SynonymStore(self.store))
            except Exception:
                self._drop_norm_cache(con, norm_tbl, in_mem)
        elif table_exists(con, norm_tbl):
            self._drop_norm_cache(con, norm_tbl, in_mem)

    def _drop_norm_cache(self, con: DuckCon, norm_tbl: str, in_mem: bool) -> None:
        drop_rel(con, norm_tbl)
        if not in_mem and (cdir := getattr(self.store, "cache_dir", None)) is not None:
            with contextlib.suppress(OSError):
                (Path(cdir) / f"{norm_tbl}.parquet").unlink(missing_ok=True)

    def commit(self, con: DuckCon) -> None:
        if not self.has_delta:
            return
        if self.bak_ref == self.bak_view and not getattr(self.store, "in_memory", True):
            con.execute(
                f"CREATE OR REPLACE TABLE {escape_identifier(self.bak_tbl)} AS {project_select_sql(con, self.bak_view)}"
            )
            self.bak_ref = self.bak_tbl
        if self.target_pq is not None:
            self._pq_backup.stage(self.target_pq)
        pq_target = self.target_pq or Path(f"{self.source_name}.parquet")
        rows = self.store.write_parquet_atomic(self._combined_sql(con), pq_target, con=con, mount_view_as=self.tbl)
        self._update_cfg_sources(con, pq_target, rows)
        self._sync_norm_and_caches(con)
        self.committed = True

    def cleanup_temp(self, con: DuckCon) -> None:
        for obj in (self.delta_stg, self.bak_tbl, self.bak_view):
            drop_rel(con, obj)
        self._pq_backup.cleanup()

    def _restore_orig_counts(self) -> None:
        for k, old_cnt in self.orig_counts.items():
            with contextlib.suppress(Exception):
                if old_cnt is not None:
                    self.store.update_table_count(k, old_cnt)
                else:
                    self.store.clear_table_counts(k)

    def _rollback_cfg_source(self) -> None:
        canon_src = canonical_source_name(self.source_name)

        def _revert_source(cfg: dict[str, Any]) -> None:
            sources = [dict(s) if isinstance(s, Mapping) else s for s in (cfg.get("sources") or ())]
            idx = self._find_source_idx(sources, canon_src)
            if self.prev_source_entry is not None:
                if idx is not None:
                    sources[idx] = dict(self.prev_source_entry)
                else:
                    sources.append(dict(self.prev_source_entry))
            elif idx is not None:
                sources.pop(idx)
            cfg["sources"] = sources

        self.store.update_config(_revert_source)

    def rollback(self, con: DuckCon) -> None:
        if self.committed:
            self.cleanup_temp(con)
            return
        if self.cfg_written:
            with contextlib.suppress(Exception):
                self._rollback_cfg_source()
            self._restore_orig_counts()
        self._pq_backup.restore()
        drop_rel(con, self.tbl)
        if self.orig_view_sql:
            con.execute(self.orig_view_sql)
        elif self.bak_ref == self.bak_tbl and table_exists(con, self.bak_tbl):
            con.execute(f"ALTER TABLE {escape_identifier(self.bak_tbl)} RENAME TO {escape_identifier(self.tbl)}")
        self.cleanup_temp(con)
