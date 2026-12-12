"""Pre-Splink meta-blocking filtering over blocked candidate-pair parquet chunks."""

from __future__ import annotations

import contextlib
import shutil
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.predict.chunked import block_pairs_chunked
from fused_engine.predict.preflight import _pkg_attr
from fused_engine.splink_layer._compat import linker_uid_and_src_cols
from fused_engine.splink_layer.slt_scoring import drop_temp_views

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import duckdb

    from fused_engine.schemas import JobContext
    from fused_engine.splink_layer.predict import Linker


def _mb_union_select(con: Any, alias: str, tbl: str) -> str:
    cols = [c for c in su.describe_cols(con, tbl) if c.lower() != "source_dataset"]
    proj = ", ".join(su.escape_identifier(c) for c in cols)
    sel = f"{su.sql_str(alias)} AS source_dataset" + (f", {proj}" if proj else "")
    return f"SELECT {sel} FROM {su.escape_identifier(tbl)}"  # noqa: S608


def _prepare_metablocking_input(
    con: duckdb.DuckDBPyConnection, aligned_tables: Mapping[str, str], temp_views: list[str]
) -> tuple[str, str | None]:
    if len(aligned_tables) == 1:
        return next(iter(aligned_tables.values())), None
    vn = f"_fuse_mb_in_{uuid.uuid4().hex[:8]}"
    parts = [_mb_union_select(con, alias, tbl) for alias, tbl in aligned_tables.items()]
    con.execute(f"CREATE OR REPLACE TEMP VIEW {su.escape_identifier(vn)} AS {' UNION ALL BY NAME '.join(parts)}")
    temp_views.append(vn)
    return vn, "source_dataset"


def _resolve_mb_src_cols(cols: Sequence[str], source_dataset_col: str | None = None) -> tuple[str, str] | None:
    col_map = {c.lower(): c for c in cols}
    cands = (
        [source_dataset_col.strip().lower(), "source_dataset"]
        if source_dataset_col and source_dataset_col.strip()
        else ["source_dataset"]
    )
    for base in dict.fromkeys(cands):
        if (sl := col_map.get(f"{base}_l")) and (sr := col_map.get(f"{base}_r")):
            return sl, sr
    return None


def _mb_filter_mode(cols: Sequence[str], *, has_src: bool, source_dataset_col: str | None = None) -> str:
    if not has_src:
        return "uid"
    if _resolve_mb_src_cols(cols, source_dataset_col) is not None:
        return "src_uid"
    col_map = {c.lower(): c for c in cols}
    if col_map.get("join_key_l") and col_map.get("join_key_r"):
        return "join_key"
    return "uid"


def _detect_custom_src_col(
    con: duckdb.DuckDBPyConnection, bf: Path, cols: Sequence[str], *, preferred_uid: str | None, known_sources: set[str]
) -> str | None:
    if not known_sources:
        return None
    uid_l = (su.resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "").lower()
    uid_r = (su.resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "").lower()
    col_map = {c.lower(): c for c in cols}
    for low, cname in col_map.items():
        if not low.endswith("_l") or low == uid_l:
            continue
        base = low[:-2]
        r_low = f"{base}_r"
        if not base or r_low not in col_map or r_low == uid_r:
            continue
        ql, qr = su.escape_identifier(cname), su.escape_identifier(col_map[r_low])
        rows = con.execute(
            f"SELECT CAST({ql} AS VARCHAR), CAST({qr} AS VARCHAR) FROM read_parquet({su.sql_str(bf)}) WHERE {ql} IS NOT NULL AND {qr} IS NOT NULL LIMIT 8"  # noqa: S608
        ).fetchall()
        if rows and all(str(r[0]) in known_sources and str(r[1]) in known_sources for r in rows):
            return cname[:-2]
    return None


def _symmetrized_mb_select_sql(mb_table: str, mode: str) -> str:
    q_mb = su.escape_identifier(mb_table)
    if mode == "src_uid":
        return (
            f"SELECT CAST(source_dataset_l AS VARCHAR) AS sl, CAST(unique_id_l AS VARCHAR) AS ul, CAST(source_dataset_r AS VARCHAR) AS sr, CAST(unique_id_r AS VARCHAR) AS ur FROM {q_mb} "  # noqa: S608
            f"UNION "
            f"SELECT CAST(source_dataset_r AS VARCHAR) AS sl, CAST(unique_id_r AS VARCHAR) AS ul, CAST(source_dataset_l AS VARCHAR) AS sr, CAST(unique_id_l AS VARCHAR) AS ur FROM {q_mb}"
        )
    if mode == "join_key":
        return (
            f"SELECT CAST(source_dataset_l AS VARCHAR) || '-__-' || CAST(unique_id_l AS VARCHAR) AS jk_l, "  # noqa: S608
            f"CAST(source_dataset_r AS VARCHAR) || '-__-' || CAST(unique_id_r AS VARCHAR) AS jk_r FROM {q_mb} "
            f"UNION "
            f"SELECT CAST(source_dataset_r AS VARCHAR) || '-__-' || CAST(unique_id_r AS VARCHAR) AS jk_l, "
            f"CAST(source_dataset_l AS VARCHAR) || '-__-' || CAST(unique_id_l AS VARCHAR) AS jk_r FROM {q_mb}"
        )
    return (
        f"SELECT CAST(unique_id_l AS VARCHAR) AS ul, CAST(unique_id_r AS VARCHAR) AS ur FROM {q_mb} "  # noqa: S608
        f"UNION "
        f"SELECT CAST(unique_id_r AS VARCHAR) AS ul, CAST(unique_id_l AS VARCHAR) AS ur FROM {q_mb}"
    )


def _mb_join_predicate(
    cols: Sequence[str], *, preferred_uid: str | None, mode: str, source_dataset_col: str | None = None
) -> str:
    col_map = {c.lower(): c for c in cols}
    if mode == "join_key":
        q_jkl, q_jkr = su.escape_identifier(col_map["join_key_l"]), su.escape_identifier(col_map["join_key_r"])
        return f"CAST(b.{q_jkl} AS VARCHAR) = m.jk_l AND CAST(b.{q_jkr} AS VARCHAR) = m.jk_r"
    uid_l = su.resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    uid_r = su.resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    q_ul, q_ur = su.escape_identifier(uid_l), su.escape_identifier(uid_r)
    if mode == "src_uid" and (src_pair := _resolve_mb_src_cols(cols, source_dataset_col)) is not None:
        q_sl, q_sr = su.escape_identifier(src_pair[0]), su.escape_identifier(src_pair[1])
        return f"CAST(b.{q_sl} AS VARCHAR) = m.sl AND CAST(b.{q_ul} AS VARCHAR) = m.ul AND CAST(b.{q_sr} AS VARCHAR) = m.sr AND CAST(b.{q_ur} AS VARCHAR) = m.ur"
    return f"CAST(b.{q_ul} AS VARCHAR) = m.ul AND CAST(b.{q_ur} AS VARCHAR) = m.ur"


def build_metablocking_filter_sql(
    bf: Path,
    mb_table: str,
    cols: Sequence[str],
    *,
    preferred_uid: str | None,
    has_src: bool,
    symmetrized: bool = False,
    source_dataset_col: str | None = None,
) -> str:
    """Build a spillable HASH_JOIN SQL query filtering blocked parquet pairs against mb_table."""
    mode = _mb_filter_mode(cols, has_src=has_src, source_dataset_col=source_dataset_col)
    b_proj = ", ".join(f"b.{su.escape_identifier(c)}" for c in cols)
    m_ref = su.escape_identifier(mb_table) if symmetrized else "_mb_pairs"
    cte = "" if symmetrized else f"WITH _mb_pairs AS ({_symmetrized_mb_select_sql(mb_table, mode)}) "
    join_on = _mb_join_predicate(cols, preferred_uid=preferred_uid, mode=mode, source_dataset_col=source_dataset_col)
    return f"{cte}SELECT {b_proj} FROM read_parquet({su.sql_str(bf)}) AS b INNER JOIN {m_ref} AS m ON {join_on}"  # noqa: S608


def _is_metablock_chunk_cached(ctx: JobContext | None, target: Path, raw_path: Path) -> bool:
    if ctx is None:
        return False
    ctx.check_cancelled()
    if not (ctx.is_checkpoint_done("metablock_chunk", target.name) and target.is_file()):
        return False
    t_stat = target.stat()
    return t_stat.st_size > 0 and t_stat.st_mtime_ns >= raw_path.stat().st_mtime_ns and su.is_valid_parquet(target)


def _copy_passthrough_blocked_files(pairs: Sequence[tuple[Path, Path]], ctx: JobContext | None) -> list[Path]:
    out: list[Path] = []
    for rf, tf in pairs:
        if rf.resolve() == tf.resolve():
            out.append(tf)
            continue
        if _is_metablock_chunk_cached(ctx, tf, rf):
            out.append(tf)
            continue
        if ctx is not None:
            ctx.check_cancelled()
        t0 = time.perf_counter()
        tf.parent.mkdir(parents=True, exist_ok=True)
        tmp = tf.with_name(f".{tf.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            shutil.copy2(rf, tmp)
            su.replace_atomic(tmp, tf)
        except Exception:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
        if ctx is not None:
            ctx.record_checkpoint(
                "metablock_chunk",
                tf.name,
                str(tf),
                pq.read_metadata(tf).num_rows,
                int((time.perf_counter() - t0) * 1000),
            )
        out.append(tf)
    return out


def _pack_src_uid_expr(src_expr: str, uid_expr: str) -> str:
    return f"CONCAT(LENGTH(CAST({src_expr} AS VARCHAR)), ':', CAST({src_expr} AS VARCHAR), '|', CAST({uid_expr} AS VARCHAR))"


def _canonical_mb_semi_join_sql(
    bf: Path,
    m_source_sql: str,
    cols: Sequence[str],
    *,
    preferred_uid: str | None,
    has_src: bool,
    source_dataset_col: str | None = None,
) -> str:
    mode = _mb_filter_mode(cols, has_src=has_src, source_dataset_col=source_dataset_col)
    b_proj = ", ".join(f"b.{su.escape_identifier(c)}" for c in cols)
    col_map = {c.lower(): c for c in cols}
    if mode == "join_key":
        b_l = f"CAST(b.{su.escape_identifier(col_map['join_key_l'])} AS VARCHAR)"
        b_r = f"CAST(b.{su.escape_identifier(col_map['join_key_r'])} AS VARCHAR)"
        m_l = 'CAST(m."source_dataset_l" AS VARCHAR) || \'-__-\' || CAST(m."unique_id_l" AS VARCHAR)'
        m_r = 'CAST(m."source_dataset_r" AS VARCHAR) || \'-__-\' || CAST(m."unique_id_r" AS VARCHAR)'
    else:
        uid_l = su.resolve_pair_id_col(cols, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
        uid_r = su.resolve_pair_id_col(cols, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
        q_ul, q_ur = su.escape_identifier(uid_l), su.escape_identifier(uid_r)
        if mode == "src_uid" and (src_pair := _resolve_mb_src_cols(cols, source_dataset_col)) is not None:
            q_sl, q_sr = su.escape_identifier(src_pair[0]), su.escape_identifier(src_pair[1])
            b_l, b_r = _pack_src_uid_expr(f"b.{q_sl}", f"b.{q_ul}"), _pack_src_uid_expr(f"b.{q_sr}", f"b.{q_ur}")
            m_l = _pack_src_uid_expr('m."source_dataset_l"', 'm."unique_id_l"')
            m_r = _pack_src_uid_expr('m."source_dataset_r"', 'm."unique_id_r"')
        else:
            b_l, b_r = f"CAST(b.{q_ul} AS VARCHAR)", f"CAST(b.{q_ur} AS VARCHAR)"
            m_l, m_r = 'CAST(m."unique_id_l" AS VARCHAR)', 'CAST(m."unique_id_r" AS VARCHAR)'
    pred = f"LEAST({b_l}, {b_r}) = LEAST({m_l}, {m_r}) AND GREATEST({b_l}, {b_r}) = GREATEST({m_l}, {m_r})"
    return f"SELECT {b_proj} FROM read_parquet({su.sql_str(bf)}) AS b SEMI JOIN {m_source_sql} AS m ON {pred}"  # noqa: S608


def _filter_pending_mb_chunks(
    con: duckdb.DuckDBPyConnection,
    pending: Sequence[tuple[Path, Path]],
    m_source_sql: str,
    *,
    uid_col: str,
    has_src: bool,
    record_ckpt: bool,
    ctx: JobContext | None,
    source_dataset_col: str | None = None,
    known_sources: set[str] | None = None,
) -> None:
    for rf, tf in pending:
        if ctx is not None:
            ctx.check_cancelled()
        t0 = time.perf_counter()
        cols = list(pq.read_schema(rf).names)
        eff_src_col = source_dataset_col
        if has_src and _mb_filter_mode(cols, has_src=True, source_dataset_col=eff_src_col) == "uid" and known_sources:
            eff_src_col = _detect_custom_src_col(con, rf, cols, preferred_uid=uid_col, known_sources=known_sources)
        q = _canonical_mb_semi_join_sql(
            rf, m_source_sql, cols, preferred_uid=uid_col, has_src=has_src, source_dataset_col=eff_src_col
        )
        tf.parent.mkdir(parents=True, exist_ok=True)
        su.copy_parquet_atomic(con, q, tf)
        if record_ckpt and ctx is not None:
            ctx.record_checkpoint(
                "metablock_chunk",
                tf.name,
                str(tf),
                pq.read_metadata(tf).num_rows,
                int((time.perf_counter() - t0) * 1000),
            )


def _mb_link_type_for_predict(src_col: str | None, link_type: str) -> bc.MetaBlockingLinkType:
    if src_col is None:
        return "dedupe_only"
    lt = su.canonical_link_type(link_type)
    if lt == "link_only":
        return "link_only"
    return "link_and_dedupe" if lt == "link_and_dedupe" else "dedupe_only"


def _resolve_mb_pending(
    bfiles: Sequence[Path], out_dir: Path | None, ctx: JobContext | None
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    pairs = [(rf, (out_dir / rf.name) if out_dir is not None else rf) for rf in bfiles]
    if out_dir is None:
        return pairs, list(pairs)
    return pairs, [(rf, tf) for rf, tf in pairs if not _is_metablock_chunk_cached(ctx, tf, rf)]


def apply_metablocking_to_blocked_files(
    con: duckdb.DuckDBPyConnection,
    aligned_tables: Mapping[str, str],
    rules: Sequence[Any],
    bfiles: list[Path],
    *,
    uid_col: str,
    link_type: str,
    mode: bc.MetaBlockingMode = "arcs_rcnp",
    k: int = 15,
    max_block_size: int = 400,
    output_dir: Path | None = None,
    ctx: JobContext | None = None,
    source_dataset_col: str | None = None,
) -> list[Path]:
    """Optionally prune blocked candidate-pair parquet files using DuckDB meta-blocking."""
    out_dir = Path(output_dir).resolve() if output_dir is not None else None
    pairs, pending = _resolve_mb_pending(bfiles, out_dir, ctx)
    if not bfiles or not aligned_tables or bc.has_array_explode_rules(rules):
        return _copy_passthrough_blocked_files(pairs, ctx) if out_dir is not None else bfiles
    if ctx is not None:
        ctx.check_cancelled()
    if not pending:
        return [tf for _, tf in pairs]
    mb_views: list[str] = []
    mb_tmp_pq: Path | None = None
    mb_tbl: str | None = None
    try:
        in_tbl, src_col = _prepare_metablocking_input(con, aligned_tables, mb_views)
        block_cols, exact_rules = bc.split_metablocking_rule_keys(con, in_tbl, rules)
        if not block_cols and not exact_rules:
            return _copy_passthrough_blocked_files(pairs, ctx) if out_dir is not None else bfiles
        mb_lt = _mb_link_type_for_predict(src_col, link_type)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            mb_tmp_pq = out_dir / f"._fuse_mb_{uuid.uuid4().hex}.parquet"
        mb_res = bc.prune_candidate_pairs_metablocking(
            con,
            in_tbl,
            block_cols,
            unique_id_col=uid_col,
            source_dataset_col=src_col,
            link_type=mb_lt,
            mode=mode,
            k=k,
            max_block_size=max_block_size,
            exact_key_rules=exact_rules or None,
            output_parquet=mb_tmp_pq,
        )
        mb_tbl = None if mb_tmp_pq is not None else mb_res.output_table
        m_source_sql = (
            f"read_parquet({su.sql_str(mb_tmp_pq)})"
            if mb_tmp_pq is not None
            else su.escape_identifier(mb_res.output_table)
        )
        _filter_pending_mb_chunks(
            con,
            pending,
            m_source_sql,
            uid_col=uid_col,
            has_src=src_col is not None,
            record_ckpt=out_dir is not None,
            ctx=ctx,
            source_dataset_col=source_dataset_col,
            known_sources=set(aligned_tables.keys()),
        )
        return [tf for _, tf in pairs]
    finally:
        if mb_tmp_pq is not None:
            with contextlib.suppress(OSError):
                mb_tmp_pq.unlink(missing_ok=True)
        if mb_tbl is not None:
            su.drop_rel(con, mb_tbl)
        drop_temp_views(con, mb_views)


def _block_and_metablock(
    con: duckdb.DuckDBPyConnection,
    aligned_tables: Mapping[str, str],
    rules: Sequence[Any],
    bdir: Path,
    *,
    nchunks: int,
    linker: Linker,
    ctx: JobContext,
    partition_size: int,
    uid_col: str,
    eff_link_type: str,
    mb_cfg: tuple[bool, bc.MetaBlockingMode, int, int],
) -> list[Path]:
    block_fn = _pkg_attr("block_pairs_chunked", block_pairs_chunked)
    use_mb = mb_cfg[0] and not bc.has_array_explode_rules(rules)
    raw_bdir = (bdir.parent / "blocked_raw") if use_mb else bdir
    raw_bfiles: list[Path] = block_fn(
        con,
        next(iter(aligned_tables.values())),
        raw_bdir,
        num_chunks=nchunks,
        linker=linker,
        rules=rules,
        ctx=ctx,
        chunk_size=partition_size,
    )
    if not use_mb:
        return raw_bfiles
    _, linker_src_col = linker_uid_and_src_cols(linker)
    return apply_metablocking_to_blocked_files(
        con,
        aligned_tables,
        rules,
        raw_bfiles,
        uid_col=uid_col,
        link_type=eff_link_type,
        mode=mb_cfg[1],
        k=mb_cfg[2],
        max_block_size=mb_cfg[3],
        output_dir=bdir,
        ctx=ctx,
        source_dataset_col=linker_src_col,
    )
