"""Release changelog extractor and versioned artifact SHA-256 checksum writer."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

SEMVER_RE = re.compile(r"^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:-rc[1-9]\d*)?$")
_SECTION_HEADING_RE = re.compile(r"^## \[([^\]]+)\](?:\s+-\s+.*)?$")
_CHUNK_SIZE = 1024 * 1024


def _validate_version(version: str) -> str:
    if not SEMVER_RE.fullmatch(version):
        raise ValueError(f"Invalid semver {version!r}: expected strict X.Y.Z or X.Y.Z-rcN (e.g. 1.0.0, 1.0.0-rc1)")
    return version


def _slice_version_section(lines: list[str], clean_ver: str) -> tuple[str | None, list[str]]:
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        match = _SECTION_HEADING_RE.match(line)
        if match is None:
            continue
        if start_idx is not None:
            return lines[start_idx], lines[start_idx + 1 : idx]
        if match.group(1) == clean_ver:
            start_idx = idx
    if start_idx is None:
        return None, []
    return lines[start_idx], lines[start_idx + 1 :]


def extract_changelog_section(changelog_path: Path, version: str) -> str:
    clean_ver = _validate_version(version)
    if not changelog_path.is_file():
        raise FileNotFoundError(f"Changelog not found: {changelog_path}")
    lines = changelog_path.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()
    heading, body = _slice_version_section(lines, clean_ver)
    if heading is None:
        raise ValueError(f"Section '## [{clean_ver}]' not found in {changelog_path}")
    cleaned_body = "\n".join(body).strip()
    if not cleaned_body:
        raise ValueError(f"Section '## [{clean_ver}]' in {changelog_path} is empty")
    return f"{heading}\n\n{cleaned_body}\n"


def write_changelog_notes(changelog_path: Path, version: str, output_path: Path) -> str:
    section = extract_changelog_section(changelog_path, version)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(section.encode("utf-8"))
    return section


def expected_artifact_names(version: str) -> tuple[str, ...]:
    clean_ver = _validate_version(version)
    return (
        f"FUSE-{clean_ver}-win-x64.zip",
        f"FUSE-{clean_ver}-win-x64-setup.exe",
        f"FUSE-{clean_ver}-win-x64.msi",
        f"FUSE-{clean_ver}-sbom.cdx.json",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest().lower()


def write_release_checksums(dist_dir: Path, version: str) -> dict[str, str]:
    clean_ver = _validate_version(version)
    if not dist_dir.is_dir():
        raise FileNotFoundError(f"Distribution directory not found: {dist_dir}")
    present = sorted(name for name in expected_artifact_names(clean_ver) if (dist_dir / name).is_file())
    if not present:
        raise FileNotFoundError(f"No versioned release artifacts for {clean_ver} found in {dist_dir}")
    checksums: dict[str, str] = {}
    summary_lines: list[str] = []
    for name in present:
        digest = sha256_file(dist_dir / name)
        checksums[name] = digest
        line = f"{digest}  {name}\n"
        (dist_dir / f"{name}.sha256").write_bytes(line.encode("utf-8"))
        summary_lines.append(line)
    (dist_dir / "CHECKSUMS.txt").write_bytes("".join(summary_lines).encode("utf-8"))
    return checksums


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FUSE release changelog & checksum helper.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_notes = sub.add_parser("extract-changelog", help="Extract a version section from CHANGELOG.md.")
    p_notes.add_argument("--version", required=True, help="Target strict X.Y.Z or X.Y.Z-rcN semver")
    p_notes.add_argument("--changelog", type=Path, default=Path("CHANGELOG.md"), help="Path to CHANGELOG.md")
    p_notes.add_argument("--output", type=Path, required=True, help="Output markdown path")

    p_sums = sub.add_parser("write-checksums", help="Write .sha256 sidecars and sorted CHECKSUMS.txt.")
    p_sums.add_argument("--dist-dir", type=Path, default=Path("dist"), help="Directory containing release artifacts")
    p_sums.add_argument("--version", required=True, help="Target strict X.Y.Z or X.Y.Z-rcN semver")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "extract-changelog":
            write_changelog_notes(args.changelog, args.version, args.output)
            print(f"Wrote release notes for {args.version} to {args.output}")
        elif args.command == "write-checksums":
            written = write_release_checksums(args.dist_dir, args.version)
            print(f"Wrote CHECKSUMS.txt and {len(written)} .sha256 file(s) in {args.dist_dir}")
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
