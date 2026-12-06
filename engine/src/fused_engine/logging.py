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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from starlette.types import ASGIApp, Message, Receive, Scope, Send

_DEFAULT_MAX_BYTES = 50 * 1024 * 1024
_DEFAULT_BACKUP_COUNT = 5
_CONTEXT_VARS: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "_fused_log_context", default=None
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/=]+")
_TOKEN_ASSIGN_RE = re.compile(r'(?i)\bFUSED_TOKEN\s*[:=]\s*(?:"[^"]*"|\'[^\']*\'|[^\s,;"\']+)')
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b(?:SSN[-_ ]?)?\d{3}-\d{2}-\d{4}\b", re.IGNORECASE)
_SQL_TOK_RE = re.compile(
    r'"(?:""|[^"])*"|(?i:\be\'(?:\\(?:[\s\S]|$)|\'\'|[^\'\\])*(?:\'|$)|(?:\b[nbx])?\'(?:\'\'|[^\'])*(?:\'|$))|\$([A-Za-z_][A-Za-z0-9_]*|)\$[\s\S]*?(?:\$\1\$|$)|--[^\r\n]*|/\*[\s\S]*?(?:\*/|$)|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b'
)
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PATH_BOUND = r"""(?=[\\/"'\s,:;)\]}>]|$)"""
_LOG_ALLOWLIST = ("timestamp", "level", "logger", "job_id", "request_id", "step", "message", "event", "exception")
_WIN_USERS_RE = re.compile(r'(?i)[a-z]:(?:\\\\|[\\/])users(?:\\\\|[\\/])[^\\/"\'\t\r\n,;)\]}>: ]+')
_SQL_LIT_RE = re.compile(
    r"(?i)\be'(?:\\[\s\S]|''|[^'\\])*'\B|(?:\b[nbx]|\B)'(?:''|\\'(?!\B)|[^'])*'\B|\$([A-Za-z_][A-Za-z0-9_]*|)\$[\s\S]*?\$\1\$"
)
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
        return {str(k): scrub_value(x, fn) for k, x in v.items()}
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


class _DynamicStderrHandler(logging.StreamHandler):  # type: ignore[type-arg]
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


def _mask_sql_tok(m: re.Match[str]) -> str:
    t = m[0]
    if t[0] == '"':
        return t
    if t[:2] in ("--", "/*"):
        return " "
    return "?" if t[0].isdigit() else "'?'"


def redact_sql_literals(sql: str) -> str:
    if not sql:
        return sql
    return scrub_pii_paths_and_tokens(_SQL_TOK_RE.sub(_mask_sql_tok, sql).strip())


def _scrub_diag_str(text: str, tok: str | None) -> str:
    s = text.replace(tok, "[REDACTED_TOKEN]") if tok else text
    s = _WIN_USERS_RE.sub(lambda m: r"C:\\Users\\<REDACTED_USER>" if r"\\" in m[0] else r"C:\Users\<REDACTED_USER>", s)
    return _SQL_LIT_RE.sub("'?'", scrub_pii_paths_and_tokens(s))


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
