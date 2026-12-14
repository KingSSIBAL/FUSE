"""Structured logging with 50MB rotation, stderr console output, and [job_id=<id>] correlation (S-19)."""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import sys
import uuid
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from starlette.types import ASGIApp, Message, Receive, Scope, Send

_DEFAULT_MAX_BYTES = 50 * 1024 * 1024
_DEFAULT_BACKUP_COUNT = 5
_CONTEXT_VARS: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "_fused_log_context", default=None
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/=]+")
_TOKEN_ASSIGN_RE = re.compile(
    r'(?i)(?:\\"|["\'])?\bFUSED_TOKEN(?:\\"|["\'])?\s*[:=]\s*'
    r'(?:\\"(?:[^"\\\r\n]|\\\\\\\\|\\\\\\"|\\\\[^"\\\r\n]|\\[^"\\\r\n])*(?:\\")?'
    r'|"(?:[^"\\\r\n]|\\[^\r\n])*"?'
    r"|'(?:[^'\\\r\n]|\\[^\r\n])*'?"
    r"|[^\s\"',;)\]}\\]*)"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b(?:SSN[-_ ]?)?\d{3}-\d{2}-\d{4}\b", re.IGNORECASE)
_NUM_LIT_RE = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_SQL_ADJ_KEYWORDS = frozenset({"as", "from", "where", "and", "or", "union", "in", "is", "then", "else", "end"})
_SQL_CLOSING_KEYWORDS = _SQL_ADJ_KEYWORDS | frozenset(
    {
        "on",
        "by",
        "order",
        "group",
        "having",
        "limit",
        "offset",
        "returning",
        "values",
        "set",
        "into",
        "join",
        "left",
        "right",
        "inner",
        "outer",
        "cross",
        "full",
        "when",
        "like",
        "ilike",
        "not",
        "between",
        "escape",
        "collate",
        "using",
        "with",
        "select",
        "except",
        "intersect",
        "over",
        "partition",
        "asc",
        "desc",
        "nulls",
        "case",
        "cast",
        "filter",
        "for",
        "to",
        "do",
    }
)
_SQL_CLOSE_PUNCT = frozenset("\r\n,)]};+|:.=!<>-/*")
_SQL_OPEN_PREV = frozenset(" \t\v\f=(,[:\r\n")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PATH_BOUND = r"""(?=[\\/"'\s,:;)\]}>]|$)"""
_LOG_ALLOWLIST = ("timestamp", "level", "logger", "job_id", "request_id", "step", "message", "event", "exception")
_WIN_USERS_RE = re.compile(r'(?i)[a-z]:(?:\\\\|[\\/])users(?:\\\\|[\\/])[^\\/"\'\t\r\n,;)\]}>: ]+')
_DEFAULT_HOME = ""
with suppress(Exception):
    _DEFAULT_HOME = str(Path.home())


def resolve_logs_dir() -> Path:
    if env := os.environ.get("FUSE_LOG_DIR"):
        return Path(env)
    return Path(os.environ.get("APPDATA") or (_DEFAULT_HOME or Path.home())) / "FUSE" / "logs"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _format_utc_z(epoch_seconds: float | None = None) -> str:
    dt = datetime.fromtimestamp(epoch_seconds, tz=UTC) if epoch_seconds is not None else _utc_now()
    return f"{dt.strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3]}Z"


def get_context_vars() -> dict[str, Any]:
    return dict(_CONTEXT_VARS.get() or {})


def bind_context_vars(**kwargs: Any) -> None:
    cur = {**(_CONTEXT_VARS.get() or {}), **kwargs}
    if "job_id" in kwargs and kwargs["job_id"] is not None:
        cur["job_id"] = str(kwargs["job_id"])
    _CONTEXT_VARS.set(cur)


def unbind_context_vars(*keys: str) -> None:
    cur = dict(_CONTEXT_VARS.get() or {})
    for k in keys:
        cur.pop(k, None)
    _CONTEXT_VARS.set(cur)


def clear_context_vars() -> None:
    _CONTEXT_VARS.set({})


class JobContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        ctx = get_context_vars()
        record.context_vars = ctx
        record.job_id = ctx.get("job_id") or "-"
        record.utc_timestamp = _format_utc_z(record.created)
        return True


def scrub_value(v: Any, str_fn: Callable[[str], str] | None = None) -> Any:
    fn = str_fn or scrub_pii_paths_and_tokens
    if isinstance(v, str):
        return fn(v)
    if v is None or isinstance(v, (int, float, bool)):
        return v
    if isinstance(v, dict):
        out: dict[str, Any] = {}
        for k, x in v.items():
            sk = str(k)
            if sk.strip().lower() == "fused_token":
                out[sk] = "[REDACTED_TOKEN]"
            else:
                out[fn(sk)] = scrub_value(x, fn)
        return out
    if isinstance(v, (list, tuple)):
        items = [scrub_value(x, fn) for x in v]
        return tuple(items) if isinstance(v, tuple) else items
    return fn(str(v))


class JSONLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        raw_ctx = getattr(record, "context_vars", None) or get_context_vars()
        raw_sd = getattr(record, "structured_data", None) or {}
        ctx: dict[str, Any] = scrub_value(raw_ctx) if isinstance(raw_ctx, dict) else {}
        sd: dict[str, Any] = scrub_value(raw_sd) if isinstance(raw_sd, dict) else {}
        msg = scrub_pii_paths_and_tokens(record.getMessage())
        ts = getattr(record, "utc_timestamp", None) or _format_utc_z(record.created)
        lv = record.levelname.lower()
        jid = ctx.get("job_id")
        pl: dict[str, Any] = {"timestamp": ts, "level": lv, "logger": record.name, "job_id": jid}
        pl.update({"event": msg, "message": msg, **ctx, **sd})
        if record.exc_info:
            pl["exception"] = scrub_pii_paths_and_tokens(self.formatException(record.exc_info))
        elif record.exc_text:
            pl["exception"] = scrub_pii_paths_and_tokens(record.exc_text)
        return json.dumps(pl, default=str)


class ConsoleStderrFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        raw_ctx = getattr(record, "context_vars", None) or get_context_vars()
        raw_sd = getattr(record, "structured_data", None) or {}
        merged: dict[str, Any] = scrub_value(
            {**(raw_ctx if isinstance(raw_ctx, dict) else {}), **(raw_sd if isinstance(raw_sd, dict) else {})}
        )
        ts = getattr(record, "utc_timestamp", None) or _format_utc_z(record.created)
        jid = merged.get("job_id") or "-"
        extra = " ".join(f"{k}={v!r}" for k, v in merged.items() if k != "job_id")
        sfx = f" {extra}" if extra else ""
        msg = scrub_pii_paths_and_tokens(record.getMessage())
        base = f"{ts} [{record.levelname.lower()}] [job_id={jid}] {record.name}: {msg}{sfx}"
        return (
            f"{base}\n{scrub_pii_paths_and_tokens(self.formatException(record.exc_info))}" if record.exc_info else base
        )


class _DynamicStderrHandler(logging.StreamHandler[TextIO]):
    def emit(self, record: logging.LogRecord) -> None:
        if (stream := sys.stderr) is not None and not getattr(stream, "closed", False):
            self.stream = stream
            with suppress(ValueError):
                super().emit(record)


def _attach(
    root: logging.Logger,
    h: logging.Handler,
    lvl: int,
    fmt: logging.Formatter,
    *flts: logging.Filter | Callable[[logging.LogRecord], bool],
) -> None:
    h.setLevel(lvl)
    h.setFormatter(fmt)
    for flt in flts:
        h.addFilter(flt)
    root.addHandler(h)


def configure_logging(
    log_path: Path | str | None = "",
    log_level: str = "info",
    max_bytes: int = _DEFAULT_MAX_BYTES,
    backup_count: int = _DEFAULT_BACKUP_COUNT,
) -> None:
    lvl = 5 if log_level.lower() == "trace" else getattr(logging, log_level.upper(), logging.INFO)
    cf = JobContextFilter()
    root = logging.getLogger()
    root.setLevel(lvl)
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler):
            with suppress(Exception):
                h.close()
    root.handlers.clear()
    _attach(root, _DynamicStderrHandler(sys.stderr), lvl, ConsoleStderrFormatter(), cf)
    if res := ((resolve_logs_dir() / "fused_engine.log") if log_path == "" else log_path):
        try:
            tp = Path(res)
            if str(tp.parent) not in ("", "."):
                tp.parent.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(tp, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8", delay=True)
            _attach(root, fh, lvl, JSONLogFormatter(), cf)
        except OSError as exc:
            sys.stderr.write(f"Warning: Failed to configure file logging at {res}: {exc}\n")


class LogContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        hdrs = scope.get("headers", ())
        rid = next((v.decode("latin-1").strip() for k, v in hdrs if k.lower() == b"x-request-id"), "")
        rid = rid or str(uuid.uuid4())
        clear_context_vars()
        bind_context_vars(request_id=rid)

        async def _send(msg: Message) -> None:
            if msg["type"] == "http.response.start":
                kept = [h for h in msg.get("headers", ()) if h[0].lower() != b"x-request-id"]
                msg = {**msg, "headers": [*kept, (b"x-request-id", rid.encode("latin-1"))]}
            await send(msg)

        try:
            await self.app(scope, receive, _send)
        finally:
            clear_context_vars()


@lru_cache(maxsize=8)
def _compiled_env_scrubbers(
    userprofile: str | None, home: str | None, username: str | None, user: str | None
) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None]:
    variants = sorted(
        {
            v
            for hr in filter(None, (userprofile, home, _DEFAULT_HOME))
            for b in (hr.strip().rstrip("\\/"),)
            for v in (b, b.replace("\\", "/"), b.replace("\\", "\\\\"))
            if len(v) > 3
        },
        key=len,
        reverse=True,
    )
    home_re = (
        re.compile(rf"(?:{'|'.join(re.escape(v) for v in variants)}){_PATH_BOUND}", re.IGNORECASE) if variants else None
    )
    users = sorted({u for raw in (username, user) if raw and len(u := raw.strip()) >= 2}, key=len, reverse=True)
    user_re = (
        re.compile(rf"(?i)(Users|home)([\\/]+)(?:{'|'.join(re.escape(u) for u in users)}){_PATH_BOUND}")
        if users
        else None
    )
    return home_re, user_re


def scrub_pii_paths_and_tokens(text: str) -> str:
    if not text:
        return text
    tok = os.environ.get("FUSED_TOKEN", "")
    s = text.replace(tok, "[REDACTED_TOKEN]") if tok else text
    out = _TOKEN_ASSIGN_RE.sub("FUSED_TOKEN=[REDACTED_TOKEN]", _BEARER_RE.sub("Bearer [REDACTED_TOKEN]", s))
    home_re, user_re = _compiled_env_scrubbers(
        os.environ.get("USERPROFILE"), os.environ.get("HOME"), os.environ.get("USERNAME"), os.environ.get("USER")
    )
    if home_re is not None:
        out = home_re.sub("<REDACTED_USER_HOME>", out)
    if user_re is not None:
        out = user_re.sub(r"\1\2<REDACTED_USER>", out)
    return _SSN_RE.sub("[REDACTED_PII]", _EMAIL_RE.sub("[REDACTED_EMAIL]", out))


def _is_word_ch(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def _line_end_from(text: str, start: int) -> int:
    nl = text.find("\n", start)
    cr = text.find("\r", start, nl if nl != -1 else len(text))
    if cr != -1:
        return cr
    return nl if nl != -1 else len(text)


def _match_dollar_tag(text: str, start: int) -> int | None:
    n = len(text)
    if start >= n or text[start] != "$":
        return None
    i = start + 1
    if i < n and text[i] == "$":
        return i + 1
    if i >= n or not (text[i].isascii() and (text[i].isalpha() or text[i] == "_")):
        return None
    i += 1
    while i < n and _is_word_ch(text[i]):
        i += 1
    return i + 1 if i < n and text[i] == "$" else None


def _read_word_lower(text: str, start: int) -> str:
    end = start
    n = len(text)
    while end < n and _is_word_ch(text[end]):
        end += 1
    return text[start:end].lower()


def _is_opening_pos_on_line(text: str, pos: int) -> bool:
    if pos == 0:
        return True
    prev = text[pos - 1]
    if prev in _SQL_OPEN_PREV:
        return True
    return text[pos] == "'" and prev in "eEnNbBxX" and (pos < 2 or not _is_word_ch(text[pos - 2]))


def _is_valid_sql_closing_follower(text: str, after_pos: int) -> bool:
    n = len(text)
    if after_pos >= n or text[after_pos] in _SQL_CLOSE_PUNCT:
        return True
    if text[after_pos] not in " \t\v\f":
        return False
    j = after_pos + 1
    while j < n and text[j] in " \t\v\f":
        j += 1
    if j >= n or text[j] in _SQL_CLOSE_PUNCT:
        return True
    return _is_word_ch(text[j]) and _read_word_lower(text, j) in _SQL_CLOSING_KEYWORDS


def _should_reject_cross_line_close(text: str, close_pos: int, after_pos: int, rem_on_line: int) -> bool:
    if rem_on_line % 2 == 1:
        return True
    if (
        after_pos < len(text)
        and _is_word_ch(text[after_pos])
        and _read_word_lower(text, after_pos) not in _SQL_ADJ_KEYWORDS
    ):
        return True
    return _is_opening_pos_on_line(text, close_pos) and not _is_valid_sql_closing_follower(text, after_pos)


def _is_e_prefix_before(text: str, quote_pos: int) -> bool:
    return quote_pos > 0 and text[quote_pos - 1] in "eE" and (quote_pos < 2 or not _is_word_ch(text[quote_pos - 2]))


def _count_rem_single_quotes_on_line(text: str, close_pos: int) -> int:
    end = _line_end_from(text, close_pos + 1)
    allow_bs = _is_e_prefix_before(text, close_pos)
    count, j = 0, close_pos + 1
    while j < end:
        ch = text[j]
        if ch == "\\" and (allow_bs or (j + 2 < end and text[j + 1] == "'" and _is_word_ch(text[j + 2]))):
            j = min(j + 2, end)
            continue
        if ch != "'":
            j += 1
            continue
        if j + 1 < end and text[j + 1] == "'":
            j += 2
            continue
        if (
            j > 0
            and _is_word_ch(text[j - 1])
            and j + 1 < end
            and _is_word_ch(text[j + 1])
            and _read_word_lower(text, j + 1) not in _SQL_ADJ_KEYWORDS
        ):
            j += 1
            continue
        count += 1
        allow_bs = (count % 2 == 0) and _is_e_prefix_before(text, j)
        j += 1
    return count


class _SqlScanState:
    __slots__ = ("dollar_cursors", "dollar_positions", "unclosed_sq_from")

    def __init__(self) -> None:
        self.unclosed_sq_from: int | None = None
        self.dollar_positions: dict[str, list[int]] | None = None
        self.dollar_cursors: dict[str, int] = {}

    def ensure_dollar_index(self, text: str) -> dict[str, list[int]]:
        if self.dollar_positions is not None:
            return self.dollar_positions
        pos: dict[str, list[int]] = {}
        i = 0
        n = len(text)
        while i < n:
            if text[i] == "$" and (end := _match_dollar_tag(text, i)) is not None:
                pos.setdefault(text[i:end], []).append(i)
                i = end - 1
            else:
                i += 1
        self.dollar_positions = pos
        return pos


def _handle_sq_quote_hit(text: str, i: int, first_nl: int | None) -> int | None:
    if i + 1 < len(text) and text[i + 1] == "'":
        return None
    if first_nl is not None:
        rem = _count_rem_single_quotes_on_line(text, i)
        if _should_reject_cross_line_close(text, i, i + 1, rem):
            return first_nl
    return i + 1


def _scan_single_quote(text: str, quote_pos: int, *, allow_backslash: bool, state: _SqlScanState) -> int:
    if state.unclosed_sq_from is not None and quote_pos >= state.unclosed_sq_from:
        return _line_end_from(text, quote_pos + 1)
    i, n = quote_pos + 1, len(text)
    first_nl: int | None = None
    while i < n:
        ch = text[i]
        if ch in "\r\n":
            first_nl = i if first_nl is None else first_nl
            i += 1
        elif ch == "\\" and (allow_backslash or (i + 2 < n and text[i + 1] == "'" and _is_word_ch(text[i + 2]))):
            i = min(i + 2, n)
        elif ch == "'":
            if (done := _handle_sq_quote_hit(text, i, first_nl)) is not None:
                return done
            i += 2
        else:
            i += 1
    state.unclosed_sq_from = quote_pos
    return first_nl if first_nl is not None else n


def _scan_dollar_quote(text: str, idx: int, tag_end: int, state: _SqlScanState) -> int:
    tag = text[idx:tag_end]
    tag_len = tag_end - idx
    pos_list = state.ensure_dollar_index(text).get(tag, ())
    cur = state.dollar_cursors.get(tag, 0)
    while cur < len(pos_list) and pos_list[cur] < tag_end:
        cur += 1
    state.dollar_cursors[tag] = cur
    if cur >= len(pos_list):
        return _line_end_from(text, tag_end)
    close_pos = pos_list[cur]
    nl = text.find("\n", tag_end, close_pos)
    cr = text.find("\r", tag_end, nl if nl != -1 else close_pos)
    first_nl = cr if cr != -1 else nl
    if first_nl == -1:
        state.dollar_cursors[tag] = cur + 1
        return close_pos + tag_len
    after_pos = close_pos + tag_len
    line_end = _line_end_from(text, after_pos)
    rem, min_next, k = 0, after_pos, cur + 1
    while k < len(pos_list) and pos_list[k] < line_end:
        if pos_list[k] >= min_next:
            rem += 1
            min_next = pos_list[k] + tag_len
        k += 1
    if _should_reject_cross_line_close(text, close_pos, after_pos, rem):
        return first_nl
    state.dollar_cursors[tag] = cur + 1
    return after_pos


def _try_consume_sql_literal(text: str, idx: int, state: _SqlScanState) -> int | None:
    ch = text[idx]
    prev_word = idx > 0 and _is_word_ch(text[idx - 1])
    if ch == "'":
        return None if prev_word else _scan_single_quote(text, idx, allow_backslash=False, state=state)
    if ch in "eEnNbBxX" and not prev_word and idx + 1 < len(text) and text[idx + 1] == "'":
        return _scan_single_quote(text, idx + 1, allow_backslash=ch in "eE", state=state)
    if ch == "$" and (tag_end := _match_dollar_tag(text, idx)) is not None:
        return _scan_dollar_quote(text, idx, tag_end, state)
    return None


def _scrub_sql_string_literals(text: str) -> str:
    if not text:
        return text
    out: list[str] = []
    last, idx, n = 0, 0, len(text)
    state = _SqlScanState()
    while idx < n:
        if (end := _try_consume_sql_literal(text, idx, state)) is not None:
            out.append(text[last:idx])
            out.append("'?'")
            idx = last = end
        else:
            idx += 1
    out.append(text[last:])
    return "".join(out)


def _scan_quoted_ident(sql: str, idx: int) -> int:
    i, n = idx + 1, len(sql)
    while i < n:
        if sql[i] == '"':
            if i + 1 < n and sql[i + 1] == '"':
                i += 2
                continue
            return i + 1
        i += 1
    return n


def _try_consume_sql_other_token(sql: str, idx: int) -> tuple[int, str] | None:
    ch = sql[idx]
    if ch == '"':
        end = _scan_quoted_ident(sql, idx)
        return end, sql[idx:end]
    if ch == "-" and idx + 1 < len(sql) and sql[idx + 1] == "-":
        return _line_end_from(sql, idx + 2), " "
    if ch == "/" and idx + 1 < len(sql) and sql[idx + 1] == "*":
        close = sql.find("*/", idx + 2)
        return (close + 2 if close != -1 else len(sql)), " "
    if (
        ch.isascii()
        and ch.isdigit()
        and (idx == 0 or not _is_word_ch(sql[idx - 1]))
        and (m := _NUM_LIT_RE.match(sql, idx)) is not None
        and (m.end() == len(sql) or not _is_word_ch(sql[m.end()]))
    ):
        return m.end(), "?"
    return None


def redact_sql_literals(sql: str) -> str:
    if not sql:
        return sql
    out: list[str] = []
    last, idx, n = 0, 0, len(sql)
    state = _SqlScanState()
    while idx < n:
        if (other := _try_consume_sql_other_token(sql, idx)) is not None:
            out.append(sql[last:idx])
            out.append(other[1])
            idx = last = other[0]
        elif (lit_end := _try_consume_sql_literal(sql, idx, state)) is not None:
            out.append(sql[last:idx])
            out.append("'?'")
            idx = last = lit_end
        else:
            idx += 1
    out.append(sql[last:])
    return scrub_pii_paths_and_tokens("".join(out).strip())


def _scrub_diag_str(text: str, tok: str | None) -> str:
    s = text.replace(tok, "[REDACTED_TOKEN]") if tok else text
    s = _WIN_USERS_RE.sub(lambda m: r"C:\\Users\\<REDACTED_USER>" if r"\\" in m[0] else r"C:\Users\<REDACTED_USER>", s)
    return _scrub_sql_string_literals(scrub_pii_paths_and_tokens(s))


def _jl(ln: str, tok: str | None = None) -> str:
    with suppress(Exception):
        if ln.strip().startswith("{") and isinstance(o := json.loads(ln.strip()), dict):
            d = {k: scrub_value(o[k], lambda s: _scrub_diag_str(s, tok)) for k in _LOG_ALLOWLIST if k in o}
            return json.dumps(d, separators=(",", ":")) + ("\r" if ln.endswith("\r") else "")
    return _scrub_diag_str(ln, tok)


@contextmanager
def job_file_log_context(
    logs_dir: Path | None, job_id: str, *, max_retained: int = 50
) -> Generator[Path | None, None, None]:
    if logs_dir is None or str(logs_dir) == ":memory:" or not job_id:
        yield None
        return
    sid = _SAFE_FILENAME_RE.sub("_", job_id).strip("_") or "unknown"
    lf = logs_dir / (f"{sid}.log" if sid.startswith("job-") else f"job-{sid}.log")
    handler = None
    root = logging.getLogger()
    with suppress(OSError):
        logs_dir.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(lf, mode="a", encoding="utf-8")
        _attach(
            root,
            handler,
            logging.DEBUG,
            JSONLogFormatter(),
            JobContextFilter(),
            lambda r: getattr(r, "job_id", None) == job_id or get_context_vars().get("job_id") == job_id,
        )
    try:
        yield lf if handler is not None else None
    finally:
        if handler is not None:
            with suppress(Exception):
                handler.flush()
                root.removeHandler(handler)
                handler.close()
        with suppress(OSError):
            stales = sorted(logs_dir.glob("job-*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
            for stale in stales[max_retained:]:
                stale.unlink(missing_ok=True)
