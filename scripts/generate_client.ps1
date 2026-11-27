[CmdletBinding()]
param()
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$openApiPath = Join-Path $RepoRoot "openapi.json"
uv run --frozen --directory "$RepoRoot/engine" python -m fused_engine.api.export_openapi --output "$openApiPath"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$pnpmCmd = (Get-Command pnpm.cmd, pnpm.exe, pnpm -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $pnpmCmd) { $pnpmCmd = "pnpm" }
& $pnpmCmd --dir "$RepoRoot/apps/desktop" exec orval --config ./orval.config.ts
exit $LASTEXITCODE
