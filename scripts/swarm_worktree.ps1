[CmdletBinding()]
param(
    [ValidateSet("context", "py", "ui", "rust", "all")]
    [string]$Slice = "context",
    [switch]$StubOnly = $false
)

$ErrorActionPreference = "Stop"

$topRaw = (& git rev-parse --show-toplevel 2>$null)
$RepoRoot = if ($LASTEXITCODE -eq 0 -and $topRaw) {
    [System.IO.Path]::GetFullPath("$topRaw".Trim())
} else {
    (Resolve-Path (Split-Path -Parent $PSScriptRoot)).Path
}
$gitDirRaw = (& git -C $RepoRoot rev-parse --path-format=absolute --git-dir)
if ($LASTEXITCODE -ne 0 -or -not $gitDirRaw) { Write-Error "Not a git repository: '$RepoRoot'."; exit 1 }
$commonDirRaw = (& git -C $RepoRoot rev-parse --path-format=absolute --git-common-dir)
if ($LASTEXITCODE -ne 0 -or -not $commonDirRaw) { Write-Error "Unable to resolve git common dir for '$RepoRoot'."; exit 1 }

$gitDir = [System.IO.Path]::GetFullPath("$gitDirRaw".Trim()).TrimEnd('\', '/')
$commonDir = [System.IO.Path]::GetFullPath("$commonDirRaw".Trim()).TrimEnd('\', '/')
$isLinked = ($gitDir -ine $commonDir)
$mainRoot = Split-Path -Parent $commonDir

function Copy-DirIfMissing([string]$SourceDir, [string]$TargetDir, [switch]$TopFilesOnly) {
    if (-not (Test-Path -LiteralPath $SourceDir -PathType Container) -or (Test-Path -LiteralPath $TargetDir)) { return }
    if ($TopFilesOnly) {
        New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
        foreach ($f in Get-ChildItem -LiteralPath $SourceDir -File) {
            Copy-Item -LiteralPath $f.FullName -Destination (Join-Path $TargetDir $f.Name)
        }
        return
    }
    $parent = Split-Path -Parent $TargetDir
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    Copy-Item -LiteralPath $SourceDir -Destination $TargetDir -Recurse -Force
}

if ($isLinked) {
    # Isolated copies (not NTFS junctions) so worktree teardown/PS5.1 Remove-Item can never delete main's files.
    Copy-DirIfMissing (Join-Path $mainRoot "graphify-out") (Join-Path $RepoRoot "graphify-out") -TopFilesOnly
    foreach ($relDir in @(".agent", ".agents", ".opencode", "docs\adr")) {
        Copy-DirIfMissing (Join-Path $mainRoot $relDir) (Join-Path $RepoRoot $relDir)
    }
    foreach ($rootFile in @("GEMINI.md", "AGENTS.md")) {
        $mainFile = Join-Path $mainRoot $rootFile
        $wtFile = Join-Path $RepoRoot $rootFile
        if ((Test-Path -LiteralPath $mainFile -PathType Leaf) -and -not (Test-Path -LiteralPath $wtFile)) {
            Copy-Item -LiteralPath $mainFile -Destination $wtFile
        }
    }
    $mainDocs = Join-Path $mainRoot "docs"
    $wtDocs = Join-Path $RepoRoot "docs"
    if (Test-Path -LiteralPath $mainDocs -PathType Container) {
        if (-not (Test-Path -LiteralPath $wtDocs)) { New-Item -ItemType Directory -Path $wtDocs -Force | Out-Null }
        foreach ($doc in Get-ChildItem -LiteralPath $mainDocs -Filter "*.md" -File) {
            $destDoc = Join-Path $wtDocs $doc.Name
            if (-not (Test-Path -LiteralPath $destDoc)) { Copy-Item -LiteralPath $doc.FullName -Destination $destDoc }
        }
    }
}

if ($Slice -in @("py", "all")) {
    $engineDir = Join-Path $RepoRoot "engine"
    & uv sync --frozen --offline --directory $engineDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $expectedSrc = [System.IO.Path]::GetFullPath((Join-Path $engineDir "src")).TrimEnd('\', '/')
    $sitePackages = Join-Path $engineDir ".venv\Lib\site-packages"
    $pthFiles = @(Get-ChildItem -LiteralPath $sitePackages -Filter "*fused_engine*.pth" -File -ErrorAction SilentlyContinue)
    if ($pthFiles.Count -eq 0) { Write-Error "Missing editable fused_engine .pth file in '$sitePackages'."; exit 1 }
    $matchedExpected = $false
    foreach ($pth in $pthFiles) {
        foreach ($rawLine in Get-Content -LiteralPath $pth.FullName) {
            $line = $rawLine.Trim()
            if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith('#') -or ($line -cmatch '^import(?:\s|$)')) {
                continue
            }
            $target = [System.IO.Path]::GetFullPath([System.IO.Path]::Combine($sitePackages, $line)).TrimEnd('\', '/')
            if ($target -ine $expectedSrc) {
                Write-Error "Editable install isolation violation in '$($pth.FullName)': points to '$target', expected '$expectedSrc'."
                exit 1
            }
            $matchedExpected = $true
        }
    }
    if (-not $matchedExpected) {
        Write-Error "No valid editable path in '*fused_engine*.pth' matched '$expectedSrc'."
        exit 1
    }
}

if ($Slice -in @("ui", "all")) {
    $pnpmCmd = (Get-Command pnpm.cmd, pnpm.exe, pnpm -ErrorAction SilentlyContinue | Select-Object -First 1).Source
    if (-not $pnpmCmd) { $pnpmCmd = "pnpm" }
    & $pnpmCmd --dir $RepoRoot install --frozen-lockfile --offline
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($Slice -in @("rust", "all")) {
    $distDir = Join-Path $RepoRoot "apps\desktop\dist"
    if (-not (Test-Path -LiteralPath $distDir)) {
        $mainDist = Join-Path $mainRoot "apps\desktop\dist"
        if (-not $StubOnly -and $isLinked -and (Test-Path -LiteralPath $mainDist -PathType Container)) {
            Copy-Item -LiteralPath $mainDist -Destination $distDir -Recurse -Force
        } else {
            # ponytail: compile-only stub for tauri-build custom-protocol; run `pnpm --dir apps/desktop build` for real UI bundle.
            New-Item -ItemType Directory -Path $distDir -Force | Out-Null
            [System.IO.File]::WriteAllText((Join-Path $distDir "index.html"), "<!doctype html><title>FUSE</title>`n", [System.Text.UTF8Encoding]::new($false))
        }
    }
}
