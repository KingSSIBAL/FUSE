param([switch]$Fast, [switch]$Coverage, [switch]$E2E, [switch]$Audit, [switch]$SkipRust, [switch]$SkipFrontend, [switch]$SkipPython, [switch]$SkipContract, [switch]$Help)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$pathCandidates = @()
if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) { $pathCandidates += @(Join-Path $env:USERPROFILE ".cargo\bin"; Join-Path $env:USERPROFILE ".local\bin") }
if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) { $pathCandidates += @(Join-Path $env:LOCALAPPDATA "pnpm"; Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links") }
if (-not [string]::IsNullOrWhiteSpace($env:APPDATA)) { $pathCandidates += (Join-Path $env:APPDATA "npm") }
$pathEntries = @($env:PATH -split ";" | Where-Object { $_ } | ForEach-Object { $_.TrimEnd("\", "/") })
foreach ($cand in $pathCandidates) {
    $norm = $cand.TrimEnd("\", "/")
    if ((Test-Path -LiteralPath $cand -PathType Container) -and ($pathEntries -notcontains $norm)) {
        $env:PATH = "$cand;$env:PATH"
        $pathEntries += $norm
    }
}
function Invoke-Just([string[]]$JustArgs) {
    if ($SkipPython -and (Get-Command just -ErrorAction SilentlyContinue)) {
        & just --justfile "$Root/Justfile" @JustArgs
    } else {
        & uv run --frozen --directory "$Root/engine" just --justfile "$Root/Justfile" @JustArgs
    }
    exit $LASTEXITCODE
}
if ($Help) { Invoke-Just @("--list") }
if ($Audit) { Invoke-Just @("audit") }
$targets = @()
if (-not $SkipPython) { $targets += if ($Fast) { "py-fast" } else { "py" } }
if (-not $SkipContract) { $targets += "drift" }
if (-not $SkipFrontend) { $targets += if ($Fast) { "ui-fast" } else { "ui" } }
if (-not $SkipRust) { $targets += if ($Fast) { "rust-fast" } elseif ($Coverage) { @("rust-fast", "rust-cov") } else { "rust" } }
if ($E2E) { $targets += "e2e" }
if ($targets.Count -gt 0) { Invoke-Just $targets }
