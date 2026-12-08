"""Reproducible WinGet 1.6.0 multi-file manifest generator for KingSSIBAL.FUSE."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path
from typing import Any

import yaml

PACKAGE_IDENTIFIER = "KingSSIBAL.FUSE"
PACKAGE_NAME = "FUSE"
PUBLISHER = "Reijel C. Agub"
REPO_URL = "https://github.com/KingSSIBAL/FUSE"
PUBLISHER_URL = "https://github.com/KingSSIBAL"
SUPPORT_URL = f"{REPO_URL}/issues"
LICENSE_ID = "GPL-3.0-or-later"
LICENSE_URL = f"{REPO_URL}/blob/main/LICENSE"
COPYRIGHT = "Copyright (c) 2026 Reijel C. Agub"
DEFAULT_LOCALE = "en-US"
MANIFEST_VERSION = "1.6.0"
MINIMUM_OS_VERSION = "10.0.17763.0"

_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-.][0-9A-Za-z.]+)?$")
_SHA256_RE = re.compile(r"^[0-9A-Fa-f]{64}$")

_SCHEMA_HEADERS: dict[str, str] = {
    "version": f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.version.{MANIFEST_VERSION}.schema.json",
    "defaultLocale": (
        f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.defaultLocale.{MANIFEST_VERSION}.schema.json"
    ),
    "installer": (
        f"# yaml-language-server: $schema=https://aka.ms/winget-manifest.installer.{MANIFEST_VERSION}.schema.json"
    ),
}


def normalize_version(raw: str) -> str:
    """Validate and strip an optional leading 'v' from a FUSE release version."""
    cleaned = raw.strip().removeprefix("v")
    if not _VERSION_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid semantic version: {raw!r}")
    return cleaned


def normalize_sha256(raw: str) -> str:
    """Validate and normalize a SHA-256 digest to 64 uppercase hexadecimal characters."""
    cleaned = raw.strip()
    if not _SHA256_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid SHA-256 hex digest (expected 64 hex chars): {raw!r}")
    return cleaned.upper()


def compute_file_sha256(path: Path) -> str:
    """Compute an uppercase SHA-256 hex digest for a local installer file."""
    if not path.is_file():
        raise FileNotFoundError(f"Installer file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def release_asset_url(version: str, filename: str, repo_url: str = REPO_URL) -> str:
    """Build the canonical versioned GitHub Release download URL for an installer asset."""
    ver = normalize_version(version)
    return f"{repo_url.rstrip('/')}/releases/download/v{ver}/{filename}"


def build_manifest_documents(
    version: str, exe_sha256: str, msi_sha256: str, repo_url: str = REPO_URL
) -> dict[str, dict[str, Any]]:
    """Build structured WinGet 1.6.0 version, locale, and installer manifest dictionaries."""
    ver = normalize_version(version)
    exe_hash = normalize_sha256(exe_sha256)
    msi_hash = normalize_sha256(msi_sha256)
    base_repo = repo_url.rstrip("/")

    version_doc: dict[str, Any] = {
        "PackageIdentifier": PACKAGE_IDENTIFIER,
        "PackageVersion": ver,
        "DefaultLocale": DEFAULT_LOCALE,
        "ManifestType": "version",
        "ManifestVersion": MANIFEST_VERSION,
    }
    locale_doc: dict[str, Any] = {
        "PackageIdentifier": PACKAGE_IDENTIFIER,
        "PackageVersion": ver,
        "PackageLocale": DEFAULT_LOCALE,
        "Publisher": PUBLISHER,
        "PublisherUrl": PUBLISHER_URL,
        "PublisherSupportUrl": f"{base_repo}/issues",
        "Author": PUBLISHER,
        "PackageName": PACKAGE_NAME,
        "PackageUrl": base_repo,
        "License": LICENSE_ID,
        "LicenseUrl": f"{base_repo}/blob/main/LICENSE",
        "Copyright": COPYRIGHT,
        "ShortDescription": "Offline desktop entity-resolution and record-linkage workbench.",
        "Description": (
            "FUSE is an offline Windows x64 desktop entity-resolution workbench powered by "
            "DuckDB, Splink 5, and Tauri 2 for probabilistic record linkage, deduplication, "
            "clerical review, and golden-record survivorship."
        ),
        "Moniker": "fuse",
        "Tags": ["entity-resolution", "record-linkage", "deduplication", "duckdb", "splink", "offline"],
        "ReleaseNotesUrl": f"{base_repo}/releases/tag/v{ver}",
        "ManifestType": "defaultLocale",
        "ManifestVersion": MANIFEST_VERSION,
    }
    installer_doc: dict[str, Any] = {
        "PackageIdentifier": PACKAGE_IDENTIFIER,
        "PackageVersion": ver,
        "Platform": ["Windows.Desktop"],
        "MinimumOSVersion": MINIMUM_OS_VERSION,
        "UpgradeBehavior": "install",
        "Installers": [
            {
                "Architecture": "x64",
                "InstallerType": "nullsoft",
                "Scope": "user",
                "InstallerUrl": release_asset_url(ver, f"FUSE-{ver}-win-x64-setup.exe", base_repo),
                "InstallerSha256": exe_hash,
            },
            {
                "Architecture": "x64",
                "InstallerType": "wix",
                "Scope": "machine",
                "InstallerUrl": release_asset_url(ver, f"FUSE-{ver}-win-x64.msi", base_repo),
                "InstallerSha256": msi_hash,
            },
        ],
        "ManifestType": "installer",
        "ManifestVersion": MANIFEST_VERSION,
    }
    return {
        f"{PACKAGE_IDENTIFIER}.yaml": version_doc,
        f"{PACKAGE_IDENTIFIER}.locale.{DEFAULT_LOCALE}.yaml": locale_doc,
        f"{PACKAGE_IDENTIFIER}.installer.yaml": installer_doc,
    }


def render_manifest_yaml(doc: dict[str, Any]) -> str:
    """Serialize a manifest dictionary with its WinGet 1.6.0 YAML schema header comment."""
    manifest_type = str(doc["ManifestType"])
    header = _SCHEMA_HEADERS[manifest_type]
    body = yaml.safe_dump(doc, sort_keys=False, allow_unicode=False, width=120)
    return f"{header}\n{body}"


def _validate_single_manifest(filename: str, content: str, expected_type: str, ver: str) -> None:
    parsed = yaml.safe_load(content)
    if not isinstance(parsed, dict):
        raise ValueError(f"Manifest {filename} did not parse to a YAML mapping")
    expected_fields = {
        "PackageIdentifier": PACKAGE_IDENTIFIER,
        "PackageVersion": ver,
        "ManifestType": expected_type,
        "ManifestVersion": MANIFEST_VERSION,
    }
    for key, expected in expected_fields.items():
        if parsed.get(key) != expected:
            raise ValueError(f"{filename}: unexpected {key} {parsed.get(key)!r}")
    if expected_type == "installer":
        _validate_installer_entries(parsed, ver)


def validate_manifest_yaml(rendered: dict[str, str], expected_version: str) -> None:
    """Parse and validate all three rendered WinGet 1.6.0 YAML manifests."""
    ver = normalize_version(expected_version)
    expected_files = {
        f"{PACKAGE_IDENTIFIER}.yaml": "version",
        f"{PACKAGE_IDENTIFIER}.locale.{DEFAULT_LOCALE}.yaml": "defaultLocale",
        f"{PACKAGE_IDENTIFIER}.installer.yaml": "installer",
    }
    if set(rendered) != set(expected_files):
        raise ValueError(f"Unexpected manifest filenames: {sorted(rendered)}")

    for filename, expected_type in expected_files.items():
        _validate_single_manifest(filename, rendered[filename], expected_type, ver)


def _validate_installer_entries(parsed: dict[str, Any], version: str) -> None:
    installers = parsed.get("Installers")
    if not isinstance(installers, list) or len(installers) != 2:
        raise ValueError("Installer manifest must define exactly 2 x64 installers (nullsoft + wix)")
    for entry in installers:
        if not isinstance(entry, dict):
            raise ValueError("Each Installer entry must be a mapping")
        sha = str(entry.get("InstallerSha256", ""))
        if not _SHA256_RE.fullmatch(sha) or sha != sha.upper():
            raise ValueError(f"InstallerSha256 must be 64 uppercase hex chars: {sha!r}")
        url = str(entry.get("InstallerUrl", ""))
        if not url.startswith("https://") or f"v{version}/FUSE-{version}-win-x64" not in url:
            raise ValueError(f"Unexpected InstallerUrl: {url!r}")


def generate_manifests(
    version: str, exe_sha256: str, msi_sha256: str, output_dir: Path | None = None, *, dry_run: bool = False
) -> dict[str, str]:
    """Generate, validate, and optionally write WinGet 1.6.0 manifest files."""
    ver = normalize_version(version)
    docs = build_manifest_documents(ver, exe_sha256, msi_sha256)
    rendered = {name: render_manifest_yaml(doc) for name, doc in docs.items()}
    validate_manifest_yaml(rendered, ver)

    if not dry_run and output_dir is not None:
        target_dir = output_dir / ver
        target_dir.mkdir(parents=True, exist_ok=True)
        for name, content in rendered.items():
            (target_dir / name).write_text(content, encoding="utf-8", newline="\n")
    return rendered


def _resolve_hash(explicit_hash: str | None, file_path: Path | None, label: str) -> str:
    if explicit_hash:
        return normalize_sha256(explicit_hash)
    if file_path is not None:
        return compute_file_sha256(file_path)
    raise ValueError(f"Provide either --{label}-sha256 or --{label}-path")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate WinGet 1.6.0 manifests for KingSSIBAL.FUSE.")
    parser.add_argument("--version", required=True, help="Release semantic version (e.g. 0.7.0)")
    parser.add_argument("--exe-sha256", help="64-char SHA-256 hex digest for FUSE-<ver>-win-x64-setup.exe")
    parser.add_argument("--msi-sha256", help="64-char SHA-256 hex digest for FUSE-<ver>-win-x64.msi")
    parser.add_argument("--exe-path", type=Path, help="Local path to FUSE-<ver>-win-x64-setup.exe")
    parser.add_argument("--msi-path", type=Path, help="Local path to FUSE-<ver>-win-x64.msi")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("packaging/winget/manifests/k/KingSSIBAL/FUSE"),
        help="Base directory where <output-dir>/<version>/*.yaml manifests are written",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and print manifests without writing files")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for WinGet 1.6.0 manifest generation."""
    args = _parse_args(argv)
    exe_sha = _resolve_hash(args.exe_sha256, args.exe_path, "exe")
    msi_sha = _resolve_hash(args.msi_sha256, args.msi_path, "msi")
    rendered = generate_manifests(args.version, exe_sha, msi_sha, output_dir=args.output_dir, dry_run=args.dry_run)
    if args.dry_run:
        for filename, content in rendered.items():
            sys.stdout.write(f"--- {filename} ---\n{content}")
    else:
        target = args.output_dir / normalize_version(args.version)
        sys.stdout.write(f"Wrote {len(rendered)} WinGet manifests to {target}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
