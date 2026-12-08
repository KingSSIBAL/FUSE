# Contributing to FUSE

Thank you for contributing to **FUSE**! Before opening a pull request, please review our architecture boundaries, verification gates, and code standards.

## Development Setup

```powershell
# 1. Install Python engine & Node desktop dependencies
uv sync --directory engine
pnpm install

# 2. (Optional) Verify offline seed datasets & libraries
uv run --directory engine python ../tools/build_datasets.py
```

## Required Local Checks

Every pull request must pass the full cross-stack verification suite before merge:

```powershell
# Full static, contract, unit, integration, coverage, and Rust check
uv run --directory engine just -f ../Justfile check
# Equivalent PowerShell script:
pwsh -File scripts/ci_local.ps1
```

Additional targeted gates:

- **Fast inner loop:** `uv run --directory engine just -f ../Justfile fast`
- **API & client drift check:** `uv run --directory engine python ../tools/check_drift.py` (regenerate OpenAPI/Orval bindings via `scripts/generate_client.ps1` whenever FastAPI routes or Pydantic schemas change)
- **Splink compatibility check:** `uv run --directory engine python ../tools/check_splink_compat.py`
- **Low-memory & accuracy suites:** `uv run --directory engine pytest tests/integration -m "lowmem or accuracy" --tb=short -q`

## Architecture & Code Standards

- **Zero Pandas / NumPy in `fused_engine`:** Use `duckdb.DuckDBPyRelation` and `pyarrow.Table` exclusively (`import-linter` enforced).
- **Zero Runtime Network Calls:** Never download fonts, datasets, or DuckDB extensions at runtime (`autoinstall_known_extensions=false`, `autoload_known_extensions=false`).
- **Strict Static Typing & Complexity Caps:**
  - Python: `ruff` (`C90` max complexity `8`, `PLR0915` max `50` statements) + `mypy --strict` + `import-linter` + `deptry` + `vulture`.
  - TypeScript: `tsc --noEmit` (strictest 9 compiler flags), `eslint --max-warnings=0`, `knip`, Vite entry chunk `< 300 KB` / eager JS `< 900 KB`.
  - Rust: `#![forbid(unsafe_code)]`, `clippy::pedantic` (`unwrap_used = "deny"`), `cargo deny`, `cargo machete`.
- **Coverage Floors:** `>= 90%` Python branch coverage, `>= 95%` TS lines / `>= 90%` TS branches, `>= 90%` Rust lines (`just rust-cov`).
- **Security Issues:** Never report security vulnerabilities in public issues—follow [`SECURITY.md`](SECURITY.md).

## Licensing

By contributing, you agree that your contributions are licensed under **GPL-3.0-or-later** ([`LICENSE`](LICENSE)). Please read our [Code of Conduct](CODE_OF_CONDUCT.md) before participating.
