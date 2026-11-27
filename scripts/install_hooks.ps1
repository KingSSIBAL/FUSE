[CmdletBinding()]
param([switch]$Uninstall)
$ErrorActionPreference = "Stop"

$hooksDir = (& git -C $PSScriptRoot rev-parse --path-format=absolute --git-path hooks)
if ($LASTEXITCODE -ne 0 -or -not $hooksDir) { Write-Error "Not a git repository: '$PSScriptRoot'."; exit 1 }
$hooksDir = "$hooksDir".Trim()

$hookNames = @("pre-commit", "pre-push")
if ($Uninstall) {
    foreach ($hookName in $hookNames) {
        $targetHook = Join-Path $hooksDir $hookName
        if (Test-Path $targetHook) {
            Remove-Item -Path $targetHook -Force
            Write-Host "[OK] Uninstalled: $targetHook"
        }
    }
    exit 0
}

New-Item -ItemType Directory -Path $hooksDir -Force | Out-Null
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
foreach ($hookName in $hookNames) {
    $sourceHook = Join-Path $PSScriptRoot $hookName
    if (-not (Test-Path $sourceHook)) { Write-Error "Source hook file not found at: $sourceHook"; exit 1 }
    $targetHook = Join-Path $hooksDir $hookName
    if (Test-Path $targetHook) { Write-Host "Overwriting existing $hookName hook at: $targetHook" }
    $lf = [System.IO.File]::ReadAllText($sourceHook).Replace("`r`n", "`n").Replace("`r", "`n")
    [System.IO.File]::WriteAllText($targetHook, $lf, $utf8NoBom)
    Write-Host "Installed FUSE $hookName hook -> $targetHook"
}
