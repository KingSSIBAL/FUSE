import http.client
import json
import os
import re
import sys
import zipfile
from contextlib import closing, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fused_engine.logging import scrub_pii_paths_and_tokens

_TAIL, _RT, _RP = 256 * 1024, "[REDACTED_TOKEN]", r"C:\Users\<REDACTED_USER>"
_RPE, _WC = r"C:\\Users\\<REDACTED_USER>", r'[^\\/"\'\t\r\n,;)\]}>: ]+'
_BD, _WD = r"""(?=[\\/"'\s,:;)\]}>]|$)""", r"""(?=[\\/"'\t\r\n,;)\]}>:]|$)"""
_KS = re.findall(r"\S+", "timestamp level logger job_id request_id step message event exception")
_FT_P = r'(?i)fused_token=(?:\\"(?:[^"\\\r\n]|\\[^"\r\n])*(?:\\")?|'
_FT_RE = re.compile(_FT_P + r'"[^"\r\n]*"?|\'[^\'\r\n]*\'?|[^\s"\',;)\]}\\]*)')
_BH_RE = re.compile(r"(?i)\bbearer +[0-9a-f]+\b")
_SQ_RE = re.compile(r"(?i)\be'(?:\\[\s\S]|''|[^'\\])*'\B|(?:\b[nbx]|\B)'(?:''|\\'(?!\B)|[^'])*'\B|\$([A-Za-z_][A-Za-z0-9_]*|)\$[\s\S]*?\$\1\$")
_W1 = rf"(?:<REDACTED_USER>{_WC}?|{_WC})"
_WT = rf"(?:(<REDACTED_USER>){_WD}|{_W1}(?: {_WC}){{0,4}}{_WD}|{_W1})"
_WE_RE = re.compile(rf"(?i)[a-z]:\\\\users\\\\{_WT}")
_WU_RE = re.compile(rf"(?i)[a-z]:[\\/]users[\\/]{_WT}")


def scrub_sensitive_text(text: str, token: str | None = None) -> str:
    s = _BH_RE.sub(_RT, _FT_RE.sub(_RT, text))
    s = s.replace(token, _RT) if token else s
    if len(up := os.environ.get("USERPROFILE", "").strip().rstrip("\\/")) >= 3:
        s = re.sub(rf"{re.escape(up.replace('\\', '\\\\'))}{_BD}", lambda _: _RPE, s, flags=re.I)
        u2 = rf"(?:{re.escape(up)}|{re.escape(up.replace('\\', '/'))}){_BD}"
        s = re.sub(u2, lambda _: _RP, s, flags=re.I)
    s = _WE_RE.sub(lambda m: m[0] if m[1] else _RPE, s)
    s = _WU_RE.sub(lambda m: m[0] if m[1] else _RP, s)
    s = re.sub(r"(?i)\bbearer +token\b", "\x00BT\x00", s)
    return _SQ_RE.sub("'?'", scrub_pii_paths_and_tokens(s).replace("\x00BT\x00", "Bearer token"))


def _scrub_val(v: Any, tok: str | None) -> Any:
    if isinstance(v, str):
        return scrub_sensitive_text(v, tok)
    if v is None or isinstance(v, (int, float, bool)):
        return v
    if isinstance(v, dict):
        return {str(k): _scrub_val(x, tok) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_scrub_val(x, tok) for x in v]
    return scrub_sensitive_text(str(v), tok)


def _jl(ln: str, tok: str | None) -> str:
    with suppress(Exception):
        if ln.strip().startswith("{") and isinstance(o := json.loads(ln.strip()), dict):
            ks = [k for k in _KS if k in o]
            d = {k: _scrub_val(o[k], tok) for k in ks}
            return json.dumps(d, separators=(",", ":")) + ("\r" if ln.endswith("\r") else "")
    return scrub_sensitive_text(ln, tok)


def _read_tail(p: Path) -> str:
    with p.open("rb") as f:
        size = f.seek(0, os.SEEK_END)
        if size <= _TAIL:
            f.seek(0)
            return f.read(_TAIL).decode("utf-8", "replace")
        f.seek(size - _TAIL - 1)
        buf = f.read(_TAIL + 1)
    data = buf[1:]
    if buf[:1] != b"\n":
        nl = data.find(b"\n")
        data = data[nl + 1 :] if nl >= 0 else b""
    return data.decode("utf-8", "replace")


def build_diagnostics_bundle(out: Path, logs: Path, *a: Any) -> Path:  # noqa: C901  # ponytail: split when next touched
    out.parent.mkdir(parents=True, exist_ok=True)
    port, tok, ver, os_n, ar = (*a, *(None, None, "0.1.0", "windows", "x86_64")[len(a) :])[:5]
    ver, os_n, ar = ver or "0.1.0", os_n or "windows", ar or "x86_64"
    ok, err, snap = False, ("Python engine endpoint not initialized" if not port else None), None
    if port:
        try:
            with closing(http.client.HTTPConnection("127.0.0.1", int(port), timeout=3)) as conn:
                conn.request("GET", "/api/v1/system/diagnostics-snapshot", headers={"Authorization": f"Bearer {tok or ''}"})
                r = conn.getresponse()
                if r.status >= 400:
                    raise RuntimeError(f"HTTP {r.status} {r.reason}")
                raw_snap = r.read().decode("utf-8", "replace")
                try:
                    snap = json.dumps(_scrub_val(json.loads(raw_snap), tok), indent=2)
                except Exception:
                    snap = scrub_sensitive_text(raw_snap, tok)
                ok = True
        except Exception as e:
            err = scrub_sensitive_text(str(e), tok)
    ts = f"{(now := datetime.now(UTC)).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3]}Z"
    mf: dict[str, Any] = {"app_version": ver, "os": os_n, "arch": ar, "timestamp_utc": ts}
    mf.update(epoch_seconds=int(now.timestamp()), engine_reachable=ok, engine_error=err)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(mf, indent=2))
        if snap is not None:
            zf.writestr("engine_diagnostics_snapshot.json", snap)
        bs: list[Path] = []
        with suppress(OSError):
            bs = [p for p in logs.glob("sidecar_boot.log*") if p.is_file()]
        top: list[Path] = []
        if bs:
            with suppress(OSError):
                top = [max(bs, key=lambda p: (p.stat().st_mtime, p.name))]
        for lp in filter(Path.is_file, (logs / "rust_panic.log", logs / "native_crash.log", *top)):
            with suppress(OSError):
                zf.writestr(lp.name, scrub_sensitive_text(_read_tail(lp), tok))
        if (ep := logs / "fused_engine.log").is_file():
            with suppress(OSError):
                zf.writestr("fused_engine.log", "\n".join(_jl(x, tok) for x in _read_tail(ep).split("\n")))
    return out


if __name__ == "__main__":
    tk = os.environ.get("FUSED_DIAG_TOKEN") or None
    if sys.argv[1:2] == ["bundle"]:
        op, ld, pt = [*sys.argv[2:5], "", "", ""][:3]
        build_diagnostics_bundle(Path(op), Path(ld), int(pt) if pt else None, tk, *sys.argv[5:])
