"""Reservoir review-pool generation, link-type sidecars, and prior-pool discovery."""

from __future__ import annotations

import contextlib
import logging
import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from fused_engine import sqlutil as su
from fused_engine.predict.preflight import _PROGRESS_TOTAL, _part_sort_key, _pkg_attr, _valid_parquet_files
from fused_engine.splink_layer import predict as _sp
from fused_engine.storage.manifest import POOL_META_KEY
from fused_engine.storage.models import ModelVersion, canonical_model_version_id

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import duckdb

    from fused_engine.schemas import JobContext

_BASE_EMPTY = (
    ("join_key_l", "CAST(0 AS BIGINT) AS join_key_l"),
    ("join_key_r", "CAST(0 AS BIGINT) AS join_key_r"),
    ("match_key", "CAST('0' AS VARCHAR) AS match_key"),
    ("match_weight", "CAST(0.0 AS DOUBLE) AS match_weight"),
    ("match_probability", "CAST(0.0 AS DOUBLE) AS match_probability"),
    ("pair_id", "CAST(0 AS UBIGINT) AS pair_id"),
)


def _resolve_scored_paths(src: Path | Sequence[Path | str] | str) -> list[Path]:
    if isinstance(src, (list, tuple)):
        out = [Path(x).resolve() for x in src]
        if bad := next((p for p in out if not p.is_file()), None):
            raise FileNotFoundError(f"Scored file does not exist: '{bad}'")
        return out
    if isinstance(src, (str, Path)):
        p = Path(src).resolve()
        if p.is_dir():
            return sorted(_valid_parquet_files(p.glob("*.parquet")), key=_part_sort_key)
        if p.is_file():
            return [p]
        if p.parent.is_dir() and ("*" in p.name or "?" in p.name):
            return sorted((f for f in p.parent.glob(p.name) if f.is_file()), key=_part_sort_key)
        raise FileNotFoundError(f"Scored directory or file does not exist: '{p}'")
    raise TypeError(f"Unsupported scored_dir_or_files type: {type(src)}")


_SRC_NAME_HINTS = ("source", "dataset", "origin", "src")
_INTERNAL_PAIR_PFX = ("tf_", "gamma_", "bf_", "mw_")


def _resolve_pool_src_cols(
    cols: Sequence[str], col_map: Mapping[str, str], uid_l: str, uid_r: str, preferred_src: str | None = None
) -> tuple[str | None, str | None]:
    if (
        preferred_src
        and (pl := col_map.get(f"{preferred_src.lower()}_l"))
        and (pr := col_map.get(f"{preferred_src.lower()}_r"))
    ):
        return pl, pr
    if (sl := col_map.get("source_dataset_l")) and (sr := col_map.get("source_dataset_r")):
        return sl, sr
    uid_bases = {uid_l[:-2].lower() for u in (uid_l,) if u.lower().endswith("_l")} | {
        uid_r[:-2].lower() for u in (uid_r,) if u.lower().endswith("_r")
    }
    paired: list[tuple[str, str, str]] = []
    for c in cols:
        cl = c.lower()
        if not cl.endswith("_l") or cl.startswith(_INTERNAL_PAIR_PFX):
            continue
        base = cl[:-2]
        if base in uid_bases or base in ("join_key", "unique_id", "id", "uid") or f"{base}_r" not in col_map:
            continue
        paired.append((base, c, col_map[f"{base}_r"]))
    if hint := next(((cl, cr) for b, cl, cr in paired if any(h in b for h in _SRC_NAME_HINTS)), None):
        return hint
    is_skinny = "match_key" in col_map and not any(c.lower().startswith(_INTERNAL_PAIR_PFX) for c in cols)
    return (paired[0][1], paired[0][2]) if (is_skinny and len(paired) == 1) else (None, None)


def _jk_expr(
    cols: list[str],
    col_map: Mapping[str, str],
    s: str,
    preferred_uid: str | None = None,
    *,
    multi_source: bool = False,
    src_col: str | None = None,
) -> str:
    uid = su.resolve_pair_id_col(cols, s, preferred_uid=preferred_uid)
    eff_src = src_col or col_map.get(f"source_dataset_{s}")
    if expr := su.format_join_key_expr(uid, eff_src, col_map.get(f"join_key_{s}"), s, multi_source=multi_source):
        return expr
    raise ValueError(f"Scored input files must contain 'join_key_{s}' or 'unique_id_{s}' column. Found: {cols}")


def _infer_pool_multi_source(
    con: duckdb.DuckDBPyConnection,
    input_paths: list[Path],
    col_map: Mapping[str, str],
    multi_source: bool | None,
    *,
    src_l: str | None = None,
    src_r: str | None = None,
) -> bool:
    if multi_source is not None:
        return multi_source
    eff_sl = src_l or col_map.get("source_dataset_l")
    eff_sr = src_r or col_map.get("source_dataset_r")
    if not eff_sl or not eff_sr:
        return False
    flist = ", ".join(su.sql_str(p) for p in input_paths)
    c_sl = su.canon_src_sql(su.escape_identifier(eff_sl))
    c_sr = su.canon_src_sql(su.escape_identifier(eff_sr))
    with contextlib.suppress(Exception):
        q = f"SELECT 1 FROM read_parquet([{flist}], union_by_name=true) WHERE {c_sl} != {c_sr} LIMIT 1"  # noqa: S608
        return con.execute(q).fetchone() is not None
    return False


def _write_empty_pool(con: duckdb.DuckDBPyConnection, input_paths: list[Path], target_path: Path) -> Path:
    if input_paths:
        cols, bnames = list(pq.read_schema(input_paths[0]).names), {k for k, _ in _BASE_EMPTY}
        col_map = {c.lower(): c for c in cols}
        sel = [su.escape_identifier(col_map[k]) if k in col_map else ex for k, ex in _BASE_EMPTY] + [
            su.escape_identifier(c) for c in cols if c.lower() not in bnames
        ]
        q_empty = f"SELECT {', '.join(sel)} FROM read_parquet({su.sql_str(input_paths[0])}) WHERE 1=0"  # noqa: S608
    else:
        q_empty = f"SELECT {', '.join(ex for _, ex in _BASE_EMPTY)} WHERE 1=0"
    su.copy_parquet_atomic(con, q_empty, target_path)
    return target_path


def generate_review_pool(
    con: duckdb.DuckDBPyConnection,
    scored_dir_or_files: Path | Sequence[Path | str] | str,
    output_path: Path | str,
    threshold_weight: float = 0.0,
    pool_size: int = 200_000,
    boundary_width: float = 6.0,
    seed: int = 42,
    *,
    preferred_uid: str | None = None,
    preferred_src: str | None = None,
    multi_source: bool | None = None,
) -> Path:
    if not str(output_path).endswith(".parquet"):
        raise ValueError(f"output_path must end with '.parquet', got '{output_path}'")
    target_path = Path(output_path).resolve()
    input_paths = _resolve_scored_paths(scored_dir_or_files)
    if not input_paths or pool_size <= 0 or sum(pq.read_metadata(p).num_rows for p in input_paths) == 0:
        return _write_empty_pool(con, input_paths, target_path)
    cols = list(pq.read_schema(input_paths[0]).names)
    col_map = {c.lower(): c for c in cols}
    if (mw_col := col_map.get("match_weight")) is None:
        raise ValueError(f"Scored input files must contain 'match_weight' column. Found columns: {cols}")
    q_mw = su.escape_identifier(mw_col)
    def_jk_l = col_map.get("join_key_l", "join_key_l")
    def_jk_r = col_map.get("join_key_r", "join_key_r")
    uid_l = su.resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default=def_jk_l) or def_jk_l
    uid_r = su.resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default=def_jk_r) or def_jk_r
    src_l, src_r = _resolve_pool_src_cols(cols, col_map, uid_l, uid_r, preferred_src=preferred_src)
    is_multi = _infer_pool_multi_source(con, input_paths, col_map, multi_source, src_l=src_l, src_r=src_r)
    q_uid_l = su.escape_identifier(uid_l)
    q_uid_r = su.escape_identifier(uid_r)
    sl = f"COALESCE(CAST({su.escape_identifier(src_l)} AS VARCHAR), 'default')" if src_l else "'default'"
    sr = f"COALESCE(CAST({su.escape_identifier(src_r)} AS VARCHAR), 'default')" if src_r else "'default'"
    exprs = [su.escape_identifier(c) for c in cols]
    names = list(cols)
    mp_expr = f"1.0 / (1.0 + pow(2.0, -{q_mw})) AS {su.escape_identifier('match_probability')}"
    extras: list[tuple[str, str]] = [
        ("join_key_l", _jk_expr(cols, col_map, "l", preferred_uid=preferred_uid, multi_source=is_multi, src_col=src_l)),
        ("join_key_r", _jk_expr(cols, col_map, "r", preferred_uid=preferred_uid, multi_source=is_multi, src_col=src_r)),
        ("unique_id_l", f"{q_uid_l} AS {su.escape_identifier('unique_id_l')}"),
        ("unique_id_r", f"{q_uid_r} AS {su.escape_identifier('unique_id_r')}"),
        ("match_key", "'0' AS match_key"),
        ("match_probability", mp_expr),
    ]
    if src_l and src_r:
        extras.extend(
            (
                ("source_dataset_l", f"{sl} AS {su.escape_identifier('source_dataset_l')}"),
                ("source_dataset_r", f"{sr} AS {su.escape_identifier('source_dataset_r')}"),
            )
        )
    for cn, ce in extras:
        if cn.lower() not in col_map:
            exprs.append(ce)
            names.append(cn)
    names_lower = {n.lower() for n in names}
    acols = ", ".join(su.escape_identifier(c) for c in names)
    flist = ", ".join(su.sql_str(p) for p in input_paths)
    q_pid = su.escape_identifier(col_map.get("pair_id", "pair_id"))
    pid_sel = "" if "pair_id" in names_lower else f", {_sp.canonical_pair_id_sql(sl, q_uid_l, sr, q_uid_r)} AS {q_pid}"
    eff_seed = su.resolve_project_seed(override_seed=seed)
    q = (
        f"WITH sampled AS ("  # noqa: S608
        f"SELECT {acols} FROM (SELECT {', '.join(exprs)} FROM read_parquet([{flist}], union_by_name=true) WHERE ABS({q_mw} - {float(threshold_weight)}) <= {float(boundary_width)}) "
        f"USING SAMPLE reservoir({int(pool_size)} ROWS) REPEATABLE ({eff_seed})"
        f") SELECT {acols}{pid_sel} FROM sampled ORDER BY {q_uid_l}, {q_uid_r}, {q_pid}"
    )
    su.copy_parquet_atomic(con, q, target_path)
    return target_path


def _parse_pool_meta_value(raw: str) -> tuple[str, int] | None:
    lt_raw, sep, seed_raw = raw.strip().partition("|")
    if not lt_raw.strip():
        return None
    try:
        stored_seed = int(seed_raw.strip()) if sep else 42
    except ValueError:
        return None
    return su.normalize_link_mode(lt_raw), stored_seed


def read_pool_link_type(pool_path: Path) -> tuple[str, int] | None:
    """Read (link_type, seed) from Parquet schema metadata, falling back to legacy .link_type sidecars."""
    if pool_path.is_file():
        with contextlib.suppress(Exception):
            schema_meta = pq.read_schema(pool_path).metadata or {}
            if (raw_bytes := schema_meta.get(POOL_META_KEY)) is not None:
                return _parse_pool_meta_value(raw_bytes.decode("utf-8"))
    sidecar = pool_path.with_suffix(".link_type")
    if sidecar.is_file():
        with contextlib.suppress(OSError, UnicodeDecodeError):
            return _parse_pool_meta_value(sidecar.read_text(encoding="utf-8"))
    return None


def _pool_link_type_matches(pool_path: Path, expected_link_type: str | None, *, seed: int | None = None) -> bool:
    if expected_link_type is None and seed is None:
        return True
    if (parsed := read_pool_link_type(pool_path)) is None:
        return False
    stored_lt, stored_seed = parsed
    lt_ok = expected_link_type is None or stored_lt == su.normalize_link_mode(expected_link_type)
    seed_ok = seed is None or stored_seed == su.resolve_project_seed(override_seed=seed)
    return lt_ok and seed_ok


def write_pool_link_type(pool_path: Path, link_type: str, seed: int = 42) -> None:
    """Embed normalized '<link_type>|<seed>' into Parquet schema metadata (zero .link_type text sidecars)."""
    eff_seed = su.resolve_project_seed(override_seed=seed)
    payload = f"{su.normalize_link_mode(link_type)}|{eff_seed}".encode()
    if not pool_path.is_file():
        return
    tmp = pool_path.with_name(f".{pool_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tbl = pq.read_table(pool_path)
        meta = dict(tbl.schema.metadata or {})
        meta[POOL_META_KEY] = payload
        pq.write_table(tbl.replace_schema_metadata(meta), tmp, compression="zstd", row_group_size=122_880)
        su.replace_atomic(tmp, pool_path)
        with contextlib.suppress(OSError):
            pool_path.with_suffix(".link_type").unlink(missing_ok=True)
    except Exception as exc:
        logging.getLogger(__name__).warning("Failed to embed fuse_pool_meta into %s: %s", pool_path, exc)
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


_write_pool_link_type = write_pool_link_type


def _find_prior_pool(
    pool_dir: Path,
    mv: ModelVersion | None,
    current_pfile: Path,
    *,
    link_type: str | None = None,
    seed: int | None = None,
) -> Path | None:
    if not pool_dir.is_dir():
        return None
    if mv is not None and mv.parent_version:
        pc = canonical_model_version_id(mv.parent_version)
        for name in (f"review_pool_{pc}.parquet", f"review_pool_{mv.parent_version}.parquet"):
            if (
                (cand := pool_dir / name).is_file()
                and su.is_valid_parquet(cand)
                and _pool_link_type_matches(cand, link_type, seed=seed)
            ):
                return cand
    pools = sorted(
        (
            p
            for p in pool_dir.glob("review_pool_*.parquet")
            if p.is_file() and su.is_valid_parquet(p) and _pool_link_type_matches(p, link_type, seed=seed)
        ),
        key=lambda p: (int(m.group(1)) if (m := re.search(r"(\d+)$", p.stem)) else 0, p.name),
    )
    other = [p for p in pools if p.resolve() != current_pfile.resolve()]
    return other[-1] if other else (pools[-1] if pools else None)


def _finalize_review_pool(
    con: duckdb.DuckDBPyConnection,
    ctx: JobContext,
    cfg: dict[str, Any],
    params: dict[str, Any],
    sfiles: list[Path],
    pfile: Path,
    center: float,
    pool_size: int,
    eff_link_type: str,
    sdict: dict[str, Any],
    mode: str,
) -> None:
    gen_pool = _pkg_attr("generate_review_pool", generate_review_pool)
    try:
        ctx.check_cancelled()
        ctx.report_progress(920, _PROGRESS_TOTAL, eta_s=2)
        seed = su.resolve_project_seed(cfg, params.get("seed"))
        su.apply_deterministic_seed(con, seed)
        is_multi = su.normalize_link_mode(eff_link_type) not in ("dedupe", "dedupe_only")
        pref_uid = sdict.get("unique_id_column_name")
        pref_src = sdict.get("source_dataset_column_name") or cfg.get("source_dataset_column_name")
        gen_pool(
            con,
            sfiles,
            pfile,
            threshold_weight=center,
            pool_size=pool_size,
            seed=seed,
            preferred_uid=pref_uid,
            preferred_src=pref_src,
            multi_source=is_multi,
        )
        pool_rows = pq.read_metadata(pfile).num_rows
        if pool_rows == 0 and any(pq.read_metadata(sf).num_rows > 0 for sf in sfiles):
            gen_pool(
                con,
                sfiles,
                pfile,
                threshold_weight=center,
                pool_size=pool_size,
                boundary_width=1e9,
                seed=seed,
                preferred_uid=pref_uid,
                preferred_src=pref_src,
                multi_source=is_multi,
            )
            pool_rows = pq.read_metadata(pfile).num_rows
        _write_pool_link_type(pfile, eff_link_type, seed=seed)
        ctx.record_checkpoint("pool", "0_0", str(pfile), pool_rows, 0)
    except Exception as exc:
        if (
            mode == "pool"
            or type(exc).__name__ in ("JobCancelledException", "InterruptException")
            or ctx.is_cancelled()
        ):
            raise
