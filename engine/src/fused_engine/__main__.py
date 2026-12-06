"""Entrypoint for FUSE Engine sidecar with < 1.8s FUSED_READY handshake (P-15)."""

from __future__ import annotations

import argparse
import faulthandler
import json
import logging
import os
import signal
import sys
import threading
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, TextIO

import uvicorn
import uvicorn.server

from fused_engine import __version__
from fused_engine.governor import MemoryGovernor
from fused_engine.logging import configure_logging as init_engine_logging
from fused_engine.logging import resolve_logs_dir

if TYPE_CHECKING:
    import socket
    from collections.abc import Generator

logger = logging.getLogger("fused_engine.sidecar")
_FAULT_LOG_HANDLE: TextIO | None = None
_LOOPBACK_HOSTS: dict[str, str] = {"127.0.0.1": "127.0.0.1", "::1": "::1", "[::1]": "::1", "localhost": "localhost"}


def _enable_native_faulthandler() -> None:
    global _FAULT_LOG_HANDLE
    if _FAULT_LOG_HANDLE is not None:
        return
    try:
        (log_dir := resolve_logs_dir()).mkdir(parents=True, exist_ok=True)
        _FAULT_LOG_HANDLE = (log_dir / "native_crash.log").open("a", encoding="utf-8")
        faulthandler.enable(file=_FAULT_LOG_HANDLE, all_threads=True)
    except OSError:
        with suppress(Exception):
            faulthandler.enable(all_threads=True)


def parse_port(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Port must be an integer, got {value!r}") from None
    if not (0 <= port <= 65535):
        raise argparse.ArgumentTypeError(f"Port must be between 0 and 65535, got {port}")
    return port


def parse_host(value: str) -> str:
    norm = value.strip().lower()
    if norm not in _LOOPBACK_HOSTS:
        raise argparse.ArgumentTypeError(f"Host must be loopback (127.0.0.1, ::1, or localhost), got {value!r}")
    return _LOOPBACK_HOSTS[norm]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fused-engine", description="FUSE backend engine sidecar.")
    p.add_argument("--port", type=parse_port, default=0)
    p.add_argument("--host", type=parse_host, default="127.0.0.1")
    lvls = ["critical", "error", "warning", "info", "debug", "trace"]
    p.add_argument("--log-level", type=str, default="info", choices=lvls)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


class SidecarServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.bound_port: int | None = None

    @contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        sigs = getattr(uvicorn.server, "HANDLED_SIGNALS", (signal.SIGINT, signal.SIGTERM))
        orig = {sig: signal.signal(sig, self.handle_exit) for sig in sigs}
        try:
            yield
        finally:
            for sig, h in orig.items():
                signal.signal(sig, h)

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        if self.started:
            socks = (sk for s in (self.servers or ()) for sk in s.sockets)
            self.bound_port = next(
                (int(a[1]) for sk in socks if isinstance(a := sk.getsockname(), tuple) and len(a) >= 2), None
            )
            if self.bound_port is None:
                raise RuntimeError("Failed to determine bound port from active server sockets")
            info = json.dumps({"port": self.bound_port, "pid": os.getpid(), "version": __version__})
            sys.stdout.write(f"FUSED_READY {info}\n")
            sys.stdout.flush()


def _check_vc_redistributable() -> None:
    if sys.platform == "win32":
        import ctypes

        for dll in ("vcruntime140.dll", "msvcp140.dll"):
            try:
                ctypes.WinDLL(dll)
            except OSError:
                sys.stderr.write(f"WARNING: Missing {dll}. Install VC++ 2015-2022 Redistributable (x64).\n")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not (os.environ.get("FUSED_TOKEN") or "").strip():
        sys.stderr.write("ERROR: FUSED_TOKEN environment variable must be set and non-empty.\n")
        return 2
    _enable_native_faulthandler()
    _check_vc_redistributable()
    from fused_engine.app import create_app

    app = create_app(defer_warmup=True)
    init_engine_logging(log_level=args.log_level)
    with suppress(Exception):
        gov = MemoryGovernor()
        av = gov.format_bytes_for_duckdb(gov.get_memory_info().available_bytes)
        lm = gov.format_bytes_for_duckdb(gov.calculate_duckdb_memory_limit())
        logger.info("Governor initialized: RAM %s avail, DuckDB %s, %d threads", av, lm, gov.calculate_threads())
    cfg = uvicorn.Config(
        app, host=args.host, port=args.port, log_config=None, log_level=args.log_level, access_log=False
    )
    app.state.server = server = SidecarServer(cfg)
    try:
        server.run()
        return 0
    except KeyboardInterrupt:
        return 0
    except SystemExit as exc:
        return 0 if exc.code is None else (exc.code if isinstance(exc.code, int) else 1)


if __name__ == "__main__":
    sys.exit(main())
