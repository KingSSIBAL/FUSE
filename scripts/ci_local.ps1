param([switch]$Fast, [switch]$E2E, [switch]$Audit, [switch]$SkipRust, [switch]$SkipFrontend, [switch]$SkipPython, [switch]$SkipContract, [switch]$Help)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if ($Help) { uv run --frozen --directory "$Root/engine" just --justfile "$Root/Justfile" --list; exit $LASTEXITCODE }
if ($Audit) { uv run --frozen --directory "$Root/engine" just --justfile "$Root/Justfile" audit; exit $LASTEXITCODE }
if ($E2E) { uv run --frozen --directory "$Root/engine" just --justfile "$Root/Justfile" e2e; exit $LASTEXITCODE }
$targets = @()
if (-not $SkipPython) { $targets += if ($Fast) { "py-fast" } else { "py" } }
if (-not $SkipContract) { $targets += "drift" }
if (-not $SkipFrontend) { $targets += if ($Fast) { "ui-fast" } else { "ui" } }
if (-not $SkipRust) { $targets += if ($Fast) { "rust-fast" } else { "rust" } }
if ($targets.Count -gt 0) { uv run --frozen --directory "$Root/engine" just --justfile "$Root/Justfile" @targets; exit $LASTEXITCODE }
