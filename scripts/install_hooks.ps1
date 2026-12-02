[CmdletBinding()]
param([switch]$Uninstall)
$ErrorActionPreference = "Stop"

$hooksDir = (& git -C $PSScriptRoot rev-parse --path-format=absolute --git-path hooks)
if ($LASTEXITCODE -ne 0 -or -not $hooksDir) { Write-Error "Not a git repository: '$PSScriptRoot'."; exit 1 }
$hooksDir = "$hooksDir".Trim()

$hookNames = @("pre-commit", "pre-push")
$postCheckoutPath = Join-Path $hooksDir "post-checkout"
$fuseBlockPattern = '(?ms)\r?\n?# fuse-worktree-hook-start.*?# fuse-worktree-hook-end\r?\n?'
$fusePostCheckoutBlock = @'
# fuse-worktree-hook-start
# Auto-hydrate gitignored context (GEMINI.md, docs/, graphify-out/) on new linked worktrees.
(
if [ "$1" = "0000000000000000000000000000000000000000" ] && [ "$3" = "1" ]; then
    _FUSE_GD_RAW="$(git rev-parse --git-dir 2>/dev/null || true)"
    _FUSE_CD_RAW="$(git rev-parse --git-common-dir 2>/dev/null || true)"
    if [ -n "$_FUSE_GD_RAW" ] && [ -n "$_FUSE_CD_RAW" ]; then
        _FUSE_GD=$(CDPATH= cd "$_FUSE_GD_RAW" 2>/dev/null && pwd)
        _FUSE_CD=$(CDPATH= cd "$_FUSE_CD_RAW" 2>/dev/null && pwd)
        if [ -n "$_FUSE_CD" ] && [ "$_FUSE_GD" != "$_FUSE_CD" ]; then
            _FUSE_TOP="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
            _FUSE_SCRIPT="$_FUSE_TOP/scripts/swarm_worktree.ps1"
            [ -f "$_FUSE_SCRIPT" ] || _FUSE_SCRIPT="$(dirname -- "$_FUSE_CD")/scripts/swarm_worktree.ps1"
            if [ -f "$_FUSE_SCRIPT" ]; then
                if command -v cygpath >/dev/null 2>&1; then
                    _FUSE_SCRIPT="$(cygpath -w "$_FUSE_SCRIPT" 2>/dev/null || printf '%s' "$_FUSE_SCRIPT")"
                fi
                powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "$_FUSE_SCRIPT" -Slice context >/dev/null
            fi
        fi
    fi
fi
)
# fuse-worktree-hook-end
'@.Replace("`r`n", "`n").Replace("`r", "`n")

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)

if ($Uninstall) {
    foreach ($hookName in $hookNames) {
        $targetHook = Join-Path $hooksDir $hookName
        if (Test-Path $targetHook) {
            Remove-Item -Path $targetHook -Force
            Write-Host "[OK] Uninstalled: $targetHook"
        }
    }
    if (Test-Path $postCheckoutPath) {
        $existing = [System.IO.File]::ReadAllText($postCheckoutPath).Replace("`r`n", "`n").Replace("`r", "`n")
        $cleaned = [regex]::Replace($existing, $fuseBlockPattern, "`n").TrimEnd()
        if ($cleaned -eq "" -or $cleaned -eq "#!/bin/sh") {
            Remove-Item -Path $postCheckoutPath -Force
            Write-Host "[OK] Uninstalled: $postCheckoutPath"
        } else {
            [System.IO.File]::WriteAllText($postCheckoutPath, $cleaned + "`n", $utf8NoBom)
            Write-Host "[OK] Removed FUSE worktree block from: $postCheckoutPath"
        }
    }
    exit 0
}

New-Item -ItemType Directory -Path $hooksDir -Force | Out-Null
foreach ($hookName in $hookNames) {
    $sourceHook = Join-Path $PSScriptRoot $hookName
    if (-not (Test-Path $sourceHook)) { Write-Error "Source hook file not found at: $sourceHook"; exit 1 }
    $targetHook = Join-Path $hooksDir $hookName
    if (Test-Path $targetHook) { Write-Host "Overwriting existing $hookName hook at: $targetHook" }
    $lf = [System.IO.File]::ReadAllText($sourceHook).Replace("`r`n", "`n").Replace("`r", "`n").TrimEnd("`n") + "`n"
    [System.IO.File]::WriteAllText($targetHook, $lf, $utf8NoBom)
    Write-Host "Installed FUSE $hookName hook -> $targetHook"
}

$basePostCheckout = if (Test-Path $postCheckoutPath) {
    $raw = [System.IO.File]::ReadAllText($postCheckoutPath).Replace("`r`n", "`n").Replace("`r", "`n")
    [regex]::Replace($raw, $fuseBlockPattern, "`n").TrimEnd()
} else {
    "#!/bin/sh"
}
if ([string]::IsNullOrWhiteSpace($basePostCheckout)) {
    $basePostCheckout = "#!/bin/sh"
}
[System.IO.File]::WriteAllText($postCheckoutPath, $basePostCheckout + "`n`n" + $fusePostCheckoutBlock + "`n", $utf8NoBom)
Write-Host "Installed FUSE worktree block -> $postCheckoutPath"
