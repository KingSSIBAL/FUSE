# FUSE Linux Docker Mutation Testing Runner (Python fork pool, Stryker UI, Rust core)
[CmdletBinding()]
param(
    [ValidateSet("py", "ui", "rust", "shell")]
    [string]$Stack = $(if (-not [string]::IsNullOrWhiteSpace($env:stack)) { $env:stack } else { "py" }),
    [string]$Modules = $(if (-not [string]::IsNullOrWhiteSpace($env:modules)) { $env:modules } else { "comparisons" }),
    [string]$Test = $(if ($null -ne $env:test) { $env:test } else { "" }),
    [string]$Files = $(if ($null -ne $env:files) { $env:files } else { "" }),
    [string]$TestFiles = $(if ($null -ne $env:test_files) { $env:test_files } else { "" }),
    [string]$Diff = $(if ($null -ne $env:diff) { $env:diff } else { "" }),
    [string]$Shard = $(if ($null -ne $env:shard) { $env:shard } else { "" }),
    [int]$Workers = $(if (-not [string]::IsNullOrWhiteSpace($env:workers)) { [int]$env:workers } else { 0 }),
    [string]$Extra = $(if ($null -ne $env:extra) { $env:extra } else { "" }),
    [switch]$Rebuild,
    [switch]$NoBuild,
    [switch]$ResetVolumes
)
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false

$ImageName = "fuse-mutation:local"
$ShadowVolumes = @(
    "fuse-mut-venv",
    "fuse-mut-target",
    "fuse-mut-node-modules",
    "fuse-mut-desktop-node-modules",
    "fuse-mut-cache"
)

function Invoke-NativeAllowStderr([scriptblock]$Command) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Command } finally { $ErrorActionPreference = $prev }
}

function Get-FileSha256([string]$Path) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.IO.File]::ReadAllBytes($Path)
        $hash = $sha.ComputeHash($bytes)
        return ([System.BitConverter]::ToString($hash)).Replace("-", "").ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
}

function Normalize-UiGlobList([string]$Raw, [switch]$AddTestExclusions) {
    if ([string]::IsNullOrWhiteSpace($Raw)) { return "" }
    $items = [System.Collections.Generic.List[string]]::new()
    foreach ($tok in ($Raw -split '[,\s]+')) {
        if ([string]::IsNullOrWhiteSpace($tok)) { continue }
        $norm = (($tok -replace '^[.][/\\]', '') -replace '^apps[/\\]desktop[/\\]', '') -replace '\\', '/'
        if (-not $items.Contains($norm)) { $items.Add($norm) }
    }
    if ($AddTestExclusions) {
        foreach ($ex in @('!src/**/*.test.ts', '!src/**/*.test.tsx')) {
            if (-not $items.Contains($ex)) { $items.Add($ex) }
        }
    }
    return ($items -join ',')
}

if ($Stack -notin @("py", "ui", "rust", "shell")) {
    [Console]::Error.WriteLine("Invalid stack '$Stack' (expected py, ui, rust, or shell)")
    exit 1
}
if ($Workers -eq 0) {
    if ($Stack -eq "py") { $Workers = 8 }
    elseif ($Stack -eq "ui") { $Workers = 6 }
    else { $Workers = 4 }
}
if ($Workers -lt 1 -or $Workers -gt 16) {
    [Console]::Error.WriteLine("Invalid workers count (must be 1..16): $Workers")
    exit 1
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    [Console]::Error.WriteLine("Docker CLI ('docker') not found on PATH.")
    exit 1
}
$null = Invoke-NativeAllowStderr { & docker info 2>&1 }
if ($LASTEXITCODE -ne 0) {
    [Console]::Error.WriteLine("Docker daemon is not running or unreachable. Start Docker Desktop (Linux containers) and retry.")
    exit 1
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$dockerfilePath = Join-Path $PSScriptRoot "Dockerfile.mutation"
if (-not (Test-Path -LiteralPath $dockerfilePath -PathType Leaf)) {
    [Console]::Error.WriteLine("Missing Dockerfile: $dockerfilePath")
    exit 1
}

if ($ResetVolumes) {
    Write-Output "Resetting Docker mutation volumes..."
    Invoke-NativeAllowStderr { & docker volume rm -f @ShadowVolumes } | Out-Null
}

$dfHash = Get-FileSha256 -Path $dockerfilePath
$existingLabelsJson = (Invoke-NativeAllowStderr { & docker image inspect $ImageName --format '{{json .Config.Labels}}' 2>$null } | Out-String).Trim()
$imageExists = ($LASTEXITCODE -eq 0)
$existingLabel = ""
if ($imageExists -and -not [string]::IsNullOrWhiteSpace($existingLabelsJson) -and $existingLabelsJson -ne "null") {
    $labelsObj = $existingLabelsJson | ConvertFrom-Json
    $existingLabel = [string]$labelsObj.'fuse.dockerfile.sha256'
}

if ($NoBuild) {
    if (-not $imageExists) {
        [Console]::Error.WriteLine("Docker image '$ImageName' not found and -NoBuild was specified.")
        exit 1
    }
} elseif ($Rebuild -or -not $imageExists -or ($existingLabel -ne $dfHash)) {
    $emptyCtx = Join-Path ([System.IO.Path]::GetTempPath()) ("fuse-docker-ctx-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
    New-Item -ItemType Directory -Path $emptyCtx -Force | Out-Null
    try {
        Write-Output "Building $ImageName (sha256=$($dfHash.Substring(0, 12)))..."
        Invoke-NativeAllowStderr { & docker build -f $dockerfilePath --label "fuse.dockerfile.sha256=$dfHash" -t $ImageName $emptyCtx }
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } finally {
        Remove-Item -Recurse -Force $emptyCtx -ErrorAction SilentlyContinue
    }
}

$normFiles = Normalize-UiGlobList -Raw $Files -AddTestExclusions
$normTestFiles = Normalize-UiGlobList -Raw $TestFiles

$dockerArgs = [System.Collections.Generic.List[string]]::new()
$dockerArgs.Add("run")
$dockerArgs.Add("--rm")
$dockerArgs.Add("--init")
if ($Stack -eq "shell") {
    $dockerArgs.Add("-it")
}
$dockerArgs.Add("--shm-size=2g")
$dockerArgs.Add("--tmpfs")
$dockerArgs.Add("/tmp:rw,exec,size=4g")
$dockerArgs.Add("-w")
$dockerArgs.Add("/work")

foreach ($mount in @(
    "${repoRoot}:/work",
    "fuse-mut-venv:/work/engine/.venv",
    "fuse-mut-target:/work/target",
    "fuse-mut-node-modules:/work/node_modules",
    "fuse-mut-desktop-node-modules:/work/apps/desktop/node_modules",
    "fuse-mut-cache:/cache"
)) {
    $dockerArgs.Add("-v")
    $dockerArgs.Add($mount)
}

$envVars = [ordered]@{
    "FUSE_DOCKER_STACK"      = $Stack
    "FUSE_DOCKER_MODULES"    = $Modules
    "FUSE_DOCKER_TEST"       = $Test
    "FUSE_DOCKER_FILES"      = $normFiles
    "FUSE_DOCKER_TEST_FILES" = $normTestFiles
    "FUSE_DOCKER_DIFF"       = $Diff
    "FUSE_DOCKER_SHARD"      = $Shard
    "FUSE_DOCKER_WORKERS"    = "$Workers"
    "FUSE_DOCKER_EXTRA"      = $Extra
    "COVERAGE_FILE"          = "/tmp/fuse-cov/.coverage"
    "UV_LINK_MODE"           = "copy"
}
foreach ($kv in $envVars.GetEnumerator()) {
    $dockerArgs.Add("-e")
    $dockerArgs.Add("$($kv.Key)=$($kv.Value)")
}

$dockerArgs.Add($ImageName)

if ($Stack -eq "shell") {
    $dockerArgs.Add("bash")
} else {
    $bashLines = @(
        'set -euo pipefail',
        'case "$FUSE_DOCKER_STACK" in',
        '  py)',
        '    mkdir -p /cache/uv /cache/duckdb-ext /cache/fuse-mutation /tmp/fuse-cov',
        '    lock_hash="$(sha256sum /work/engine/uv.lock | awk ''{print $1}'')"',
        '    if [ ! -x /work/engine/.venv/bin/python ] || [ "$(cat /work/engine/.venv/.uv-lock.sha256 2>/dev/null || true)" != "$lock_hash" ]; then',
        '      uv sync --directory /work/engine --frozen',
        '      printf ''%s\n'' "$lock_hash" > /work/engine/.venv/.uv-lock.sha256',
        '    fi',
        '    if [ ! -f /cache/duckdb-ext/.v1.5.6.ready ]; then',
        '      uv run --frozen --directory /work/engine python -c ''import duckdb, os, pathlib; ext = pathlib.Path(os.environ["FUSE_DUCKDB_EXTENSIONS_DIR"]).expanduser(); ext.mkdir(parents=True, exist_ok=True); c = duckdb.connect(":memory:", config={"extension_directory": str(ext)}); c.execute("INSTALL excel"); c.execute("INSTALL splink_udfs FROM community")''',
        '      touch /cache/duckdb-ext/.v1.5.6.ready',
        '    fi',
        '    args=(-NoLogo -NoProfile -File /work/tools/run_mutation.ps1 -Modules "$FUSE_DOCKER_MODULES" -Workers "$FUSE_DOCKER_WORKERS")',
        '    if [ -n "${FUSE_DOCKER_TEST:-}" ]; then args+=(-Test "$FUSE_DOCKER_TEST"); fi',
        '    if [ -n "${FUSE_DOCKER_DIFF:-}" ]; then args+=(-Diff "$FUSE_DOCKER_DIFF"); fi',
        '    if [ -n "${FUSE_DOCKER_SHARD:-}" ]; then args+=(-Shard "$FUSE_DOCKER_SHARD"); fi',
        '    pwsh "${args[@]}"',
        '    ;;',
        '  ui)',
        '    mkdir -p /cache/pnpm-store /cache/stryker',
        '    lock_hash="$(sha256sum /work/pnpm-lock.yaml | awk ''{print $1}'')"',
        '    if [ ! -d /work/apps/desktop/node_modules/@stryker-mutator ] || [ "$(cat /work/node_modules/.pnpm-lock.sha256 2>/dev/null || true)" != "$lock_hash" ]; then',
        '      pnpm --dir /work install --frozen-lockfile',
        '      printf ''%s\n'' "$lock_hash" > /work/node_modules/.pnpm-lock.sha256',
        '    fi',
        '    args=(run --concurrency "$FUSE_DOCKER_WORKERS" --incrementalFile /cache/stryker/stryker-incremental.json)',
        '    if [ -n "${FUSE_DOCKER_FILES:-}" ]; then args+=(--mutate "$FUSE_DOCKER_FILES"); fi',
        '    if [ -n "${FUSE_DOCKER_TEST_FILES:-}" ]; then args+=(--testFiles "$FUSE_DOCKER_TEST_FILES"); fi',
        '    if [ -n "${FUSE_DOCKER_EXTRA:-}" ]; then read -r -a extra_arr <<< "$FUSE_DOCKER_EXTRA"; args+=("${extra_arr[@]}"); fi',
        '    pnpm --dir /work/apps/desktop exec stryker "${args[@]}"',
        '    ;;',
        '  rust)',
        '    mkdir -p /cache/cargo',
        '    if [ -z "${FUSED_PYTHON_PATH:-}" ]; then export FUSED_PYTHON_PATH="$(uv python find 3.12)"; fi',
        '    just mutate-rust-core "${FUSE_DOCKER_DIFF:-}" "$FUSE_DOCKER_WORKERS" "${FUSE_DOCKER_EXTRA:-}"',
        '    ;;',
        '  *)',
        '    echo "Unknown stack: $FUSE_DOCKER_STACK" >&2',
        '    exit 1',
        '    ;;',
        'esac'
    )
    $bashText = ($bashLines -join "`n")
    $bashB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($bashText))
    $dockerArgs.Add("bash")
    $dockerArgs.Add("-lc")
    $dockerArgs.Add("printf %s $bashB64 | base64 -d | bash -s")
}

Invoke-NativeAllowStderr { & docker @dockerArgs }
exit $LASTEXITCODE
