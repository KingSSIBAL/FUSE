"""Unit tests for tools/generate_sbom.py offline license resolution and SPDX gate."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from cyclonedx.schema import SchemaVersion
from cyclonedx.validation.json import JsonStrictValidator

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_sbom_mod() -> Any:
    script_path = _REPO_ROOT / "tools" / "generate_sbom.py"
    spec = importlib.util.spec_from_file_location("fuse_test_generate_sbom", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_spdx_normalization_and_cyclonedx_entry_formatting() -> None:
    # Arrange
    mod = _load_sbom_mod()

    # Act & Assert
    assert mod._normalize_spdx_expression("mit") == "MIT"
    assert mod._normalize_spdx_expression("Apache-2.0 / MIT") == "Apache-2.0 OR MIT"
    assert mod._normalize_spdx_expression("(MIT OR CC0-1.0)") == "MIT OR CC0-1.0"
    assert mod._normalize_spdx_expression("GPL-2.0+") == "GPL-2.0-or-later"
    assert mod._normalize_spdx_expression("MIT, BSD-3-Clause") is None
    assert mod._normalize_spdx_expression("UNKNOWN") is None
    assert mod._normalize_spdx_expression("Custom Proprietary License") is None

    assert mod._to_cyclonedx_licenses("MIT") == [{"license": {"id": "MIT"}}]
    assert mod._to_cyclonedx_licenses("MIT OR Apache-2.0") == [{"expression": "MIT OR Apache-2.0"}]
    assert mod._to_cyclonedx_licenses(None) == []


def test_pypi_dist_metadata_and_audited_overrides(tmp_path: Path) -> None:
    # Arrange
    mod = _load_sbom_mod()
    cases: list[tuple[str, str, list[dict[str, Any]]]] = [
        (
            "pep639-pkg",
            "Metadata-Version: 2.4\nName: pep639-pkg\nVersion: 1.0\nLicense-Expression: MPL-2.0 AND (Apache-2.0 OR MIT)\n",
            [{"expression": "MPL-2.0 AND (Apache-2.0 OR MIT)"}],
        ),
        (
            "spdx-pkg",
            "Metadata-Version: 2.1\nName: spdx-pkg\nVersion: 1.0\nLicense: BSD-3-Clause\n",
            [{"license": {"id": "BSD-3-Clause"}}],
        ),
        (
            "igraph",
            "Metadata-Version: 2.1\nName: igraph\nVersion: 1.0.0\nLicense: GNU General Public License (GPL)\n",
            [{"license": {"id": "GPL-2.0-or-later"}}],
        ),
        (
            "doublemetaphone",
            "Metadata-Version: 2.1\nName: DoubleMetaphone\nVersion: 1.2\nClassifier: License :: OSI Approved :: Artistic License\n",
            [{"license": {"id": "Artistic-2.0"}}],
        ),
        (
            "duckdb",
            "Metadata-Version: 2.1\nName: duckdb\nVersion: 1.5.6\nLicense: MIT License\n",
            [{"license": {"id": "MIT"}}],
        ),
        ("custom-pkg", "Metadata-Version: 2.1\nName: custom-pkg\nVersion: 1.0\nLicense: Custom Vendor EULA v1\n", []),
    ]

    # Act & Assert
    for pkg_name, metadata_text, expected in cases:
        dist_dir = tmp_path / f"{pkg_name.replace('-', '_')}-1.0.dist-info"
        dist_dir.mkdir()
        (dist_dir / "METADATA").write_text(metadata_text, encoding="utf-8")
        (dist_dir / "RECORD").write_text(f"{dist_dir.name}/METADATA,,\n", encoding="utf-8")
        dist = importlib_metadata.PathDistribution(dist_dir)
        assert mod._resolve_dist_licenses(dist) == expected


def test_npm_package_json_license_resolution(tmp_path: Path) -> None:
    # Arrange
    mod = _load_sbom_mod()
    direct_dir = tmp_path / "direct_pkg"
    direct_dir.mkdir()
    (direct_dir / "package.json").write_text(
        json.dumps({"name": "direct_pkg", "version": "1.0.0", "license": {"type": "MIT"}}), encoding="utf-8"
    )

    legacy_dir = tmp_path / "legacy_pkg"
    legacy_dir.mkdir()
    (legacy_dir / "package.json").write_text(
        json.dumps({"name": "legacy_pkg", "version": "1.0.0", "licenses": [{"type": "ISC"}, {"type": "BSD-3-Clause"}]}),
        encoding="utf-8",
    )

    fallback_pkg = tmp_path / "apps" / "desktop" / "node_modules" / "@scope" / "pkg"
    fallback_pkg.mkdir(parents=True)
    (fallback_pkg / "package.json").write_text(
        json.dumps({"name": "@scope/pkg", "version": "2.0.0", "license": "SEE LICENSE IN NOTICE.md"}), encoding="utf-8"
    )

    # Act & Assert
    assert mod._resolve_npm_package_license(direct_dir, tmp_path, "direct_pkg") == [{"license": {"id": "MIT"}}]
    assert mod._resolve_npm_package_license(legacy_dir, tmp_path, "legacy_pkg") == [
        {"expression": "ISC OR BSD-3-Clause"}
    ]
    assert mod._resolve_npm_package_license(None, tmp_path, "@scope/pkg") == []
    assert mod._resolve_npm_package_license(None, tmp_path, "missing-pkg") == []


def test_pinned_resources_and_spdx_validation_gate() -> None:
    # Arrange
    mod = _load_sbom_mod()

    # Act
    pinned = mod._collect_pinned(_REPO_ROOT / "tools" / "pins.toml")
    by_name = {c["name"]: c for c in pinned}

    # Assert
    assert len(pinned) == 19
    assert all(c.get("licenses") for c in pinned)
    assert by_name["python-embed-amd64"]["licenses"] == [{"license": {"id": "PSF-2.0"}}]
    assert by_name["resources/duckdb_extensions/v1.5.6/windows_amd64/excel.duckdb_extension"]["licenses"] == [
        {"license": {"id": "MIT"}}
    ]
    assert by_name["resources/labelling_tool/slt.js"]["licenses"] == [{"license": {"id": "MIT"}}]
    assert by_name["resources/labelling_tool/d3.js"]["licenses"] == [{"license": {"id": "ISC"}}]
    assert by_name["resources/libraries/seed/company_legal_forms.csv"]["licenses"] == [
        {"license": {"id": "GPL-3.0-or-later"}}
    ]

    custom_name_bom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "version": 1,
        "components": [
            {
                "type": "library",
                "name": "bad-custom",
                "version": "1.0",
                "licenses": [{"license": {"name": "Custom Non-SPDX Notice"}}],
            }
        ],
    }
    with pytest.raises(ValueError, match=r"Disallowed non-SPDX license\.name"):
        mod._validate_sbom_and_licenses(custom_name_bom)

    for missing_comp in (
        {"type": "library", "name": "no-lic-key", "version": "1.0"},
        {"type": "library", "name": "empty-lics", "version": "1.0", "licenses": []},
    ):
        missing_bom = {"bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1, "components": [missing_comp]}
        with pytest.raises(ValueError, match="Missing licenses"):
            mod._validate_sbom_and_licenses(missing_bom)

    disallowed_bom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "version": 1,
        "components": [
            {
                "type": "library",
                "name": "bad-spdx",
                "version": "1.0",
                "licenses": [{"license": {"id": "AGPL-3.0-only"}}],
            }
        ],
    }
    with pytest.raises(ValueError, match="Disallowed SPDX license"):
        mod._validate_sbom_and_licenses(disallowed_bom)


def test_real_repo_sbom_has_full_license_coverage() -> None:
    # Arrange
    mod = _load_sbom_mod()
    validator = JsonStrictValidator(SchemaVersion.V1_6)

    # Act
    sbom = mod.build_sbom(_REPO_ROOT)
    components: list[dict[str, Any]] = sbom["components"]
    missing = [c["name"] for c in components if not c.get("licenses")]
    named = [
        c["name"]
        for c in components
        if any(isinstance(e, dict) and "name" in (e.get("license") or {}) for e in c.get("licenses", []))
    ]
    by_name = {c["name"]: c for c in components}

    # Assert
    assert validator.validate_str(json.dumps(sbom)) is None
    assert len(components) >= 500
    assert missing == []
    assert named == []
    assert by_name["igraph"]["licenses"] == [{"license": {"id": "GPL-2.0-or-later"}}]
    assert by_name["doublemetaphone"]["licenses"] == [{"license": {"id": "Artistic-2.0"}}]
    assert by_name["duckdb"]["licenses"] == [{"license": {"id": "MIT"}}]
    py_names = {c["name"] for c in mod._collect_python_components(_REPO_ROOT / "engine" / "uv.lock")}
    assert {"fastapi", "duckdb", "splink"}.issubset(py_names)
    assert not ({"pytest", "schemathesis", "hypothesis", "mypy", "ruff"} & py_names)
    npm_names = {c["name"] for c in components if str(c.get("purl", "")).startswith("pkg:npm/")}
    assert {"react", "@mantine/core", "vega-embed"}.issubset(npm_names)
    for prefix in ("pkg:pypi/", "pkg:npm/", "pkg:cargo/"):
        subset = [c for c in components if str(c.get("purl", "")).startswith(prefix)]
        assert len(subset) > 0
        assert all(c.get("licenses") for c in subset)
