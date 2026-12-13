"""CSV/TSV charset sniffing and streaming UTF-8 transcoding helpers."""

from __future__ import annotations

import codecs
import contextlib
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import charset_normalizer

from fused_engine.ingest.formats import (
    _DUCKDB_ENC,
    OLE2_MAGIC,
    PARQUET_MAGIC,
    CorruptedFileError,
    SourceFormat,
    _pkg_attr,
    _unlink,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_DUCKDB_NATIVE_ENC = ("utf-8", "latin-1")
_ALIASES = {
    "ascii": "utf-8",
    "utf_8": "utf-8",
    "utf-8": "utf-8",
    "utf_16_le": "utf-16le",
    "utf-16-le": "utf-16le",
    "utf-16le": "utf-16le",
    "utf_16_be": "utf-16be",
    "utf-16-be": "utf-16be",
    "utf-16be": "utf-16be",
    "utf_32_le": "utf-32le",
    "utf-32-le": "utf-32le",
    "utf-32le": "utf-32le",
    "utf_32_be": "utf-32be",
    "utf-32-be": "utf-32be",
    "utf-32be": "utf-32be",
}
_BOM_ENCODINGS: tuple[tuple[bytes, str], ...] = (
    (b"\xef\xbb\xbf", "utf-8-sig"),
    (b"\xff\xfe\x00\x00", "utf-32le"),
    (b"\x00\x00\xfe\xff", "utf-32be"),
    (b"\xff\xfe", "utf-16le"),
    (b"\xfe\xff", "utf-16be"),
)
_LATIN = (
    "cp1250",
    "cp1252",
    "cp1254",
    "cp1257",
    "cp1258",
    "cp775",
    "cp85",
    "iso8859_1",
    "iso8859_2",
    "iso8859_3",
    "iso8859_4",
    "iso8859_9",
    "latin",
    "mac_roman",
    "mac_latin2",
    "mac_iceland",
    "mac_turkish",
    "hp_roman8",
)
_MULTIBYTE = (
    "utf_16",
    "utf-16",
    "utf_32",
    "utf-32",
    "gb",
    "big5",
    "shift_jis",
    "cp932",
    "cp949",
    "cp950",
    "euc_",
    "iso2022",
    "hz",
)


def _has_utf8_bom(path: Path) -> bool:
    with contextlib.suppress(OSError), path.open("rb") as f:
        return f.read(3) == b"\xef\xbb\xbf"
    return False


def _is_utf8_byte_error(exc: BaseException) -> bool:
    msg = f"{exc} {exc.__cause__ or ''}".lower()
    return any(tok in msg for tok in ("invalid unicode", "byte sequence", "not utf-8"))


def _decode_utf8_prefix(header: bytes) -> bool:
    try:
        header.decode("utf-8")
    except UnicodeDecodeError as e:
        if e.reason != "unexpected end of data":
            return False
        with contextlib.suppress(UnicodeDecodeError):
            header[: e.start].decode("utf-8")
            return True
        return False
    return True


def _sniff_with_normalizer(header: bytes, *, has_nul: bool) -> str | None:
    cn_mod = _pkg_attr("charset_normalizer", charset_normalizer)
    if (best := (matches := cn_mod.from_bytes(header)).best()) is None:
        return None
    enc = str(best.encoding).lower()
    if not has_nul and enc.startswith(("utf_16", "utf-16", "utf_32", "utf-32")):
        return None
    if enc in _ALIASES or enc.startswith(_MULTIBYTE):
        return _ALIASES.get(enc, enc)
    if (
        not has_nul
        and not enc.startswith(_LATIN)
        and len(header) >= 64
        and best.coherence > 0
        and not any(str(m.encoding).lower() in ("cp1252", "latin_1", "iso8859_1") for m in matches)
    ):
        return enc
    return None


def sniff_csv_charset(path: Path) -> str:
    with path.open("rb") as f:
        header = f.read(65536)
    if not header or header.startswith((OLE2_MAGIC, PARQUET_MAGIC)):
        return "utf-8"
    if b_enc := next((n for b, n in _BOM_ENCODINGS if header.startswith(b)), None):
        return b_enc
    has_nul = b"\x00" in header
    if not has_nul and _decode_utf8_prefix(header):
        return "utf-8"
    if norm_enc := _sniff_with_normalizer(header, has_nul=has_nul):
        return norm_enc
    if not has_nul:
        with contextlib.suppress(UnicodeDecodeError):
            header.decode("cp1252")
            return "cp1252"
    return "utf-8" if has_nul else "latin-1"


def _needs_csv_transcode(fmt: SourceFormat, enc: str | None) -> bool:
    el = (enc or "").lower()
    return (
        fmt in (SourceFormat.CSV, SourceFormat.TSV) and bool(el) and _DUCKDB_ENC.get(el, el) not in _DUCKDB_NATIVE_ENC
    )


def _open_transcode_decoder(encoding: str) -> codecs.IncrementalDecoder:
    py_enc = "utf-16-be" if encoding.lower() in ("utf-16be", "utf_16_be") else encoding
    try:
        return codecs.getincrementaldecoder(py_enc)(errors="replace")
    except LookupError as exc:
        raise CorruptedFileError(f"Unsupported CSV encoding '{encoding}'") from exc


def _decode_transcode_chunk(
    dec: codecs.IncrementalDecoder, chunk: bytes, fin: BinaryIO, remaining: int | None, first: bool
) -> tuple[str, int | None, bool, bool]:
    if remaining is not None:
        remaining -= len(chunk)
    truncated = remaining is not None and remaining <= 0 and bool(fin.read(1))
    txt = dec.decode(chunk, final=truncated)
    if first and txt:
        txt, first = txt.lstrip("\ufeff"), False
    if truncated and (nl := txt.rfind("\n")) != -1:
        txt = txt[: nl + 1]
    return txt, remaining, first, truncated


def _transcode_utf16be_to_utf8(
    src: Path,
    dst: Path,
    max_bytes: int | None = None,
    *,
    encoding: str = "utf-16-be",
    check_cancelled: Callable[[], None] | None = None,
) -> None:
    dec = _open_transcode_decoder(encoding)
    first, remaining, truncated = True, max_bytes, False
    with src.open("rb") as fin, dst.open("w", encoding="utf-8", newline="") as fout:
        while chunk := fin.read(min(1 << 20, remaining) if remaining is not None else (1 << 20)):
            if check_cancelled is not None:
                check_cancelled()
            txt, remaining, first, truncated = _decode_transcode_chunk(dec, chunk, fin, remaining, first)
            fout.write(txt)
            if truncated:
                break
        if not truncated and (tail := dec.decode(b"", final=True)):
            fout.write(tail.lstrip("\ufeff") if first else tail)


def maybe_transcode_csv(
    path: Path, fmt: SourceFormat, enc: str | None, *, max_bytes: int | None = None, temp_dir: Path | None = None
) -> tuple[Path, str | None, Path | None]:
    if _needs_csv_transcode(fmt, enc):
        with tempfile.NamedTemporaryFile(prefix="fused_enc_", suffix=path.suffix, dir=temp_dir, delete=False) as tf:
            tmp = Path(tf.name)
        try:
            _transcode_utf16be_to_utf8(path, tmp, max_bytes=max_bytes, encoding=enc or "utf-8")
        except Exception:
            _unlink(tmp)
            raise
        return tmp, "utf-8", tmp
    return path, enc, None
