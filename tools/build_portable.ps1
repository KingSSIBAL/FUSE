# FUSE Portable Distribution Build Script (S-13, P-15, NFR-D1, NFR-D3)
[CmdletBinding()]
param(
    [string]$DistDir = "dist",
    [string]$WebView2Dir = $null,
    [switch]$SkipCargo = $false,
    [switch]$SkipWheelhouse = $false,
    [switch]$AllowVenvFallback = $false,
    [switch]$RunTauriDriver = $false
)
$ErrorActionPreference = "Stop"

if ($AllowVenvFallback -and $env:CI -eq 'true') { throw "-AllowVenvFallback is forbidden in CI" }

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PinsPath = Join-Path $PSScriptRoot "pins.toml"
foreach ($dir in @("engine", "apps\desktop", "resources", "tools")) {
    if (-not (Test-Path (Join-Path $ProjectRoot $dir))) { throw "Missing directory: $dir" }
}
if (-not (Test-Path $PinsPath)) { throw "Missing tools/pins.toml" }

$PinnedFiles = [ordered]@{}
$PythonEmbedUrl = $null
$PythonEmbedSha256 = $null
foreach ($line in (Get-Content -Path $PinsPath)) {
    $t = $line.Trim()
    if ($t -match '^python_embed_url\s*=\s*"([^"]+)"$') { $PythonEmbedUrl = $Matches[1] }
    elseif ($t -match '^python_embed_sha256\s*=\s*"([0-9a-fA-F]{64})"$') { $PythonEmbedSha256 = $Matches[1].ToLower() }
    elseif ($t -match '^"([^"]+)"\s*=\s*"([0-9a-fA-F]{64})"$') { $PinnedFiles[$Matches[1]] = $Matches[2].ToLower() }
}
if (-not $PythonEmbedSha256) { throw "Missing python_embed_sha256 in tools/pins.toml" }
foreach ($entry in $PinnedFiles.GetEnumerator()) {
    $full = Join-Path $ProjectRoot ($entry.Key -replace '/', '\')
    if (-not (Test-Path $full)) { throw "Missing resource: $($entry.Key)" }
    if ((Get-FileHash -Path $full -Algorithm SHA256).Hash.ToLower() -ne $entry.Value) { throw "SHA-256 mismatch: $($entry.Key)" }
}

$ResolvedDist = if ([System.IO.Path]::IsPathRooted($DistDir)) { $DistDir } else { Join-Path $ProjectRoot $DistDir }
$StageDir = Join-Path $ResolvedDist "FUSE"
if (Test-Path $StageDir) {
    Get-Process -Name "FUSE", "python" -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and $_.Path.StartsWith($StageDir, [System.StringComparison]::OrdinalIgnoreCase) } |
        Stop-Process -Force -ErrorAction SilentlyContinue
    if (-not $SkipWheelhouse -and -not $SkipCargo) {
        Remove-Item -Recurse -Force $StageDir
    } else {
        Get-ChildItem -Path $StageDir -Force | Where-Object {
            -not (($SkipWheelhouse -and $_.Name -eq "python") -or ($SkipCargo -and $_.Name -eq "FUSE.exe"))
        } | Remove-Item -Recurse -Force
    }
}
New-Item -ItemType Directory -Path (Join-Path $StageDir "resources") -Force | Out-Null
Copy-Item -Recurse -Path (Join-Path $ProjectRoot "resources\*") -Destination (Join-Path $StageDir "resources")

$ExplicitWv2 = -not [string]::IsNullOrWhiteSpace($WebView2Dir)
if ($ExplicitWv2 -and -not (Test-Path $WebView2Dir -PathType Container)) {
    throw "Invalid -WebView2Dir: directory not found: $WebView2Dir"
}
$Wv2Candidate = @($WebView2Dir, $env:FUSE_WEBVIEW2_DIR, (Join-Path $ProjectRoot "WebView2"), (Join-Path $ProjectRoot "tools\WebView2")) |
    Where-Object { -not [string]::IsNullOrWhiteSpace($_) -and (Test-Path $_ -PathType Container) } | Select-Object -First 1
if ($Wv2Candidate) {
    $Wv2Root = if (Test-Path (Join-Path $Wv2Candidate "msedgewebview2.exe") -PathType Leaf) {
        $Wv2Candidate
    } else {
        Get-ChildItem -Path $Wv2Candidate -Directory |
            Where-Object { Test-Path (Join-Path $_.FullName "msedgewebview2.exe") -PathType Leaf } |
            Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $Wv2Root) { throw "Invalid WebView2 runtime directory (msedgewebview2.exe missing): $Wv2Candidate" }
    $Wv2Dest = Join-Path $StageDir "WebView2"
    New-Item -ItemType Directory -Path $Wv2Dest -Force | Out-Null
    Copy-Item -Recurse -Path (Join-Path $Wv2Root "*") -Destination $Wv2Dest -Force
}

Set-Content -Path (Join-Path $StageDir "README-FIRST-RUN.txt") -Encoding UTF8 -Value @"
FUSE: Offline Entity-Resolution Workbench
1. Double-click FUSE.exe to launch (runs 100% offline).
2. Projects and global settings live in %APPDATA%\FUSE.
"@

$PythonTargetDir = Join-Path $StageDir "python"
New-Item -ItemType Directory -Path $PythonTargetDir -Force | Out-Null
$VenvPy = Join-Path $ProjectRoot "engine\.venv\Scripts\python.exe"
$EmbedPy = Join-Path $PythonTargetDir "python.exe"
$UsedUnpinnedPythonFallback = $false

if (-not $SkipWheelhouse) {
    $DefaultPyZip = Join-Path $ProjectRoot "tools\python-3.12.8-embed-amd64.zip"
    $PyZip = @($DefaultPyZip, (Join-Path $ProjectRoot "resources\python-3.12.8-embed-amd64.zip"), (Join-Path $env:TEMP "python-3.12.8-embed-amd64.zip")) |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $PyZip -and $PythonEmbedUrl) {
        $TmpPyZip = "$DefaultPyZip.tmp"
        Remove-Item -Force $TmpPyZip -ErrorAction SilentlyContinue
        $PrevProg = $ProgressPreference
        try {
            $ProgressPreference = "SilentlyContinue"
            Write-Host "Downloading pinned Python embeddable runtime from $PythonEmbedUrl ..."
            Invoke-WebRequest -Uri $PythonEmbedUrl -OutFile $TmpPyZip -UseBasicParsing
            Move-Item -Path $TmpPyZip -Destination $DefaultPyZip -Force
            $PyZip = $DefaultPyZip
        } catch {
            Remove-Item -Force $TmpPyZip -ErrorAction SilentlyContinue
            if (-not $AllowVenvFallback -or -not (Test-Path $VenvPy)) { throw }
            Write-Warning "Download of $PythonEmbedUrl failed ($($_.Exception.Message)); using -AllowVenvFallback ($VenvPy)."
        } finally {
            $ProgressPreference = $PrevProg
        }
    }
    if ($PyZip) {
        if ((Get-FileHash -Path $PyZip -Algorithm SHA256).Hash.ToLower() -ne $PythonEmbedSha256) {
            if ($PyZip -eq $DefaultPyZip) { Remove-Item -Force $DefaultPyZip -ErrorAction SilentlyContinue }
            throw "Python embed SHA-256 mismatch"
        }
        Expand-Archive -Path $PyZip -DestinationPath $PythonTargetDir -Force
        foreach ($bin in @("$StageDir\python\python.exe", "$StageDir\python\python312.dll")) {
            $sig = Get-AuthenticodeSignature -FilePath $bin
            if ($sig.Status -ne 'Valid') {
                throw "Authenticode signature verification failed on $bin (Status=$($sig.Status))"
            }
        }
    } elseif ($AllowVenvFallback -and (Test-Path $VenvPy)) {
        $UsedUnpinnedPythonFallback = $true
        $VenvVer = (& $VenvPy -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()
        if ($LASTEXITCODE -ne 0 -or $VenvVer -ne "3.12") {
            throw "Python 3.12 required for portable fallback, found '$VenvVer' at $VenvPy"
        }
        Write-Warning "Using unpinned host Python 3.12 fallback ($VenvPy); supply python-3.12.8-embed-amd64.zip for S-13 SHA-256 verification."
        $BasePyDir = (& $VenvPy -c "import sys; print(sys.base_prefix)").Trim()
        Get-ChildItem -Path $BasePyDir -File | Where-Object { $_.Name -match '^(python.*\.(exe|dll)|vcruntime.*\.dll|LICENSE\.txt)$' } | Copy-Item -Destination $PythonTargetDir -Force
        if (Test-Path "$BasePyDir\DLLs") {
            New-Item -ItemType Directory -Path "$PythonTargetDir\DLLs" -Force | Out-Null
            Get-ChildItem "$BasePyDir\DLLs" -File | Where-Object { $_.Name -notmatch '^(tcl|tk|_tkinter|_test)' } | Copy-Item -Destination "$PythonTargetDir\DLLs" -Force
        }
        if (Test-Path "$BasePyDir\Lib") {
            New-Item -ItemType Directory -Path "$PythonTargetDir\Lib" -Force | Out-Null
            $Excl = @("site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "venv", "__pycache__")
            Get-ChildItem "$BasePyDir\Lib" | Where-Object { $Excl -notcontains $_.Name } | Copy-Item -Recurse -Destination "$PythonTargetDir\Lib" -Force
        }
    } else {
        throw "Missing python-3.12.8-embed-amd64.zip and $VenvPy"
    }
    Set-Content -Path "$PythonTargetDir\python312._pth" -Value ("python312.zip`r`nDLLs`r`nLib`r`n.`r`nLib\site-packages`r`nimport site") -Encoding ASCII
    $RuntimeReqs = Join-Path $StageDir "requirements.runtime.txt"
    & uv export --quiet --frozen --offline --no-dev --no-emit-project --python 3.12 --directory "$ProjectRoot\engine" -o $RuntimeReqs
    if ($LASTEXITCODE -ne 0) { throw "uv export failed" }
    try {
        if (-not (Test-Path $EmbedPy)) { throw "Missing staged Python at $EmbedPy" }
        $Wh = Join-Path $ProjectRoot "wheelhouse"
        $HasWheelhouse = (Test-Path $Wh) -and [bool](Get-ChildItem $Wh -Filter "*.whl" -ErrorAction SilentlyContinue)
        $PipArgs = @(
            "pip", "install",
            "--python", $EmbedPy,
            "--python-platform", "x86_64-pc-windows-msvc",
            "--python-version", "3.12",
            "--require-hashes",
            "--no-deps",
            "--target", "$PythonTargetDir\Lib\site-packages",
            "-r", $RuntimeReqs
        )
        if ($HasWheelhouse) {
            & uv @PipArgs --offline --no-index --find-links $Wh
        } else {
            $PrevEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            & uv @PipArgs --offline *>$null
            $OfflineExit = $LASTEXITCODE
            $ErrorActionPreference = $PrevEap
            if ($OfflineExit -ne 0) {
                & uv @PipArgs
            }
        }
        if ($LASTEXITCODE -ne 0) { throw "uv pip install failed" }
    } finally { Remove-Item $RuntimeReqs -Force -ErrorAction SilentlyContinue }
} elseif (-not (Test-Path $EmbedPy)) {
    throw "Missing staged Python at $EmbedPy under -SkipWheelhouse"
} elseif ($AllowVenvFallback) {
    $UsedUnpinnedPythonFallback = $true
}

$SbomArgs = @("--output", (Join-Path $StageDir "sbom.cdx.json"))
if ($UsedUnpinnedPythonFallback) { $SbomArgs += "--unpinned-python" }
& uv run --directory (Join-Path $ProjectRoot "engine") python (Join-Path $ProjectRoot "tools\generate_sbom.py") @SbomArgs
if ($LASTEXITCODE -ne 0) { throw "generate_sbom.py failed" }

$StagePkg = "$PythonTargetDir\Lib\site-packages\fused_engine"
$SrcPkg = (Resolve-Path (Join-Path $ProjectRoot "engine\src\fused_engine")).Path
if (Test-Path $StagePkg) { Remove-Item -Recurse -Force $StagePkg }
Copy-Item -LiteralPath $SrcPkg -Destination $StagePkg -Recurse -Force
Get-ChildItem -Path "$PythonTargetDir\Lib\site-packages" -Directory -Recurse -Filter "__pycache__" -Force -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
Get-ChildItem -Path "$PythonTargetDir\Lib\site-packages" -Recurse -Include "*.pyc", "*.pyo" -File -Force -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
$CompilerPy = if (Test-Path $EmbedPy) { $EmbedPy } else { $VenvPy }
if (Test-Path $CompilerPy) {
    & $CompilerPy -m compileall --invalidation-mode unchecked-hash -q -s "$PythonTargetDir\Lib\site-packages" "$PythonTargetDir\Lib\site-packages"
    if ($LASTEXITCODE -ne 0) { throw "compileall failed" }
}

if (-not $SkipCargo) {
    Push-Location "$ProjectRoot\apps\desktop"
    try { & pnpm exec -- tauri build --no-bundle -- --locked; if ($LASTEXITCODE -ne 0) { throw "tauri build failed" } }
    finally { Pop-Location }
}
$StagedExe = Join-Path $StageDir "FUSE.exe"
$ReleaseExes = @(
    "$ProjectRoot\apps\desktop\src-tauri\target\release\fuse-desktop.exe",
    "$ProjectRoot\target\release\fuse-desktop.exe",
    "$ProjectRoot\apps\desktop\src-tauri\target\release\FUSE.exe",
    "$ProjectRoot\target\release\FUSE.exe"
)
$ExeCandidates = if ($SkipCargo) { @($StagedExe) + $ReleaseExes } else { $ReleaseExes + @($StagedExe) }
$Exe = $ExeCandidates | Where-Object { Test-Path $_ -PathType Leaf } | Select-Object -First 1
if (-not $Exe) { throw "Release FUSE.exe not found" }
if ($Exe -ne $StagedExe) { Copy-Item -Path $Exe -Destination $StagedExe -Force }

$ExeItem = Get-Item -Path $StagedExe
if ($ExeItem.Length -le 1MB) { throw "Staged FUSE.exe is unexpectedly small ($($ExeItem.Length) bytes <= 1 MB)" }
$PeHeader = New-Object byte[] 2
$PeStream = [System.IO.File]::OpenRead($StagedExe)
try { [void]$PeStream.Read($PeHeader, 0, 2) } finally { $PeStream.Dispose() }
if ($PeHeader[0] -ne 0x4D -or $PeHeader[1] -ne 0x5A) { throw "Staged FUSE.exe does not start with valid MZ PE header bytes" }

$SmokeLogDir = Join-Path $env:TEMP ("fuse-smoke-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $SmokeLogDir -Force | Out-Null
$SmokeToken = [Guid]::NewGuid().ToString("N")
$Psi = New-Object System.Diagnostics.ProcessStartInfo
$Psi.FileName = $EmbedPy
$Psi.Arguments = "-m fused_engine --port 0"
$Psi.WorkingDirectory = $StageDir
$Psi.UseShellExecute = $false
$Psi.CreateNoWindow = $true
$Psi.RedirectStandardOutput = $true
$Psi.RedirectStandardError = $true
$Psi.EnvironmentVariables["FUSED_TOKEN"] = $SmokeToken
$Psi.EnvironmentVariables["FUSE_RESOURCES_DIR"] = Join-Path $StageDir "resources"
$Psi.EnvironmentVariables["FUSE_LOG_DIR"] = $SmokeLogDir
$Psi.EnvironmentVariables["FUSED_DATA_DIR"] = Join-Path $SmokeLogDir "data"
$Psi.EnvironmentVariables["PYTHONUTF8"] = "1"
$Psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1"
$Psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1"
$Proc = [System.Diagnostics.Process]::Start($Psi)
try {
    $ErrTask = $Proc.StandardError.ReadToEndAsync()
    $Sw = [System.Diagnostics.Stopwatch]::StartNew()
    $ReadyPort = $null
    $ReadyElapsedMs = 0
    while ($Sw.ElapsedMilliseconds -lt 10000) {
        $Rem = [int](10000 - $Sw.ElapsedMilliseconds)
        if ($Rem -le 0) { break }
        $LineTask = $Proc.StandardOutput.ReadLineAsync()
        if (-not $LineTask.Wait($Rem)) { break }
        $Line = $LineTask.Result
        if ($null -eq $Line) { break }
        if ($Line.Trim() -match '^FUSED_READY\s+(.+)$') {
            $ReadyElapsedMs = $Sw.ElapsedMilliseconds
            $ReadyPort = [int](($Matches[1] | ConvertFrom-Json).port)
            break
        }
    }
    if (-not $ReadyPort) {
        $ErrText = if ($ErrTask.Wait(500)) { $ErrTask.Result } else { "" }
        throw "Smoke test timed out (>10s) or failed waiting for FUSED_READY. Stderr: $ErrText"
    }
    $ColdStartCeilingMs = if ($env:FUSE_STRICT_COLD_START -eq '1') { 1800 } else { 3500 }
    Write-Host "FUSED_READY cold-start latency: ${ReadyElapsedMs} ms (budget <= ${ColdStartCeilingMs} ms)"
    if ($ReadyElapsedMs -gt $ColdStartCeilingMs) {
        throw "FUSED_READY cold-start latency ${ReadyElapsedMs} ms exceeded ceiling ${ColdStartCeilingMs} ms"
    }
    $null = $Proc.StandardOutput.ReadToEndAsync()
    $SmokeHeaders = @{ Authorization = "Bearer $SmokeToken" }
    $PaletteResp = Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:$ReadyPort/api/v1/comparisons/palette" -Headers $SmokeHeaders -TimeoutSec 20
    if (-not $PaletteResp) { throw "Smoke test warmup check /api/v1/comparisons/palette returned empty response" }
    $DatasetsResp = Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:$ReadyPort/api/v1/projects/datasets" -Headers $SmokeHeaders -TimeoutSec 20
    if (-not $DatasetsResp) { throw "Smoke test warmup check /api/v1/projects/datasets returned empty response" }
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$ReadyPort/api/v1/system/shutdown" -Headers $SmokeHeaders -TimeoutSec 5 | Out-Null
    if (-not $Proc.WaitForExit(5000)) { throw "Smoke test sidecar did not exit cleanly within 5s after shutdown" }
    if ($Proc.ExitCode -ne 0) {
        $ErrText = if ($ErrTask.Wait(500)) { $ErrTask.Result } else { "" }
        throw "Smoke test sidecar exited with code $($Proc.ExitCode). Stderr: $ErrText"
    }
    $Orphans = Get-Process -Name "python" -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and $_.Path.StartsWith($StageDir, [System.StringComparison]::OrdinalIgnoreCase) }
    if ($Orphans) { throw "Smoke test left orphan python processes in $StageDir" }
} finally {
    if ($Proc -and -not $Proc.HasExited) {
        try { $Proc.Kill() } catch {}
        try { $Proc.WaitForExit(2000) | Out-Null } catch {}
    }
    if ($Proc) { $Proc.Dispose() }
    Remove-Item -Recurse -Force $SmokeLogDir -ErrorAction SilentlyContinue
}

# Native FUSE.exe Desktop Shell, Single-Instance, & Win32 Job-Object Smoke Test
$AppSmokeDir = Join-Path $env:TEMP ("fuse-desktop-smoke-" + [Guid]::NewGuid().ToString("N"))
$AppSmokeLogs = Join-Path $AppSmokeDir "logs"
$AppSmokeData = Join-Path $AppSmokeDir "data"
$AppSmokeWv2 = Join-Path $AppSmokeDir "webview2"
New-Item -ItemType Directory -Path $AppSmokeLogs, $AppSmokeData, $AppSmokeWv2 -Force | Out-Null

function Get-StagedPythonProcesses([string]$RootDir) {
    return @(
        Get-Process -Name "python" -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -and $_.Path.StartsWith($RootDir, [System.StringComparison]::OrdinalIgnoreCase) }
    )
}

function New-StagedAppStartInfo([string]$ExePath, [string]$WorkDir, [string]$LogDir, [string]$DataDir, [string]$Wv2DataDir) {
    $Info = New-Object System.Diagnostics.ProcessStartInfo
    $Info.FileName = $ExePath
    $Info.WorkingDirectory = $WorkDir
    $Info.UseShellExecute = $false
    $Info.CreateNoWindow = $true
    $Info.EnvironmentVariables["FUSE_LOG_DIR"] = $LogDir
    $Info.EnvironmentVariables["FUSED_DATA_DIR"] = $DataDir
    $Info.EnvironmentVariables["WEBVIEW2_USER_DATA_FOLDER"] = $Wv2DataDir
    $Info.EnvironmentVariables["FUSE_RESOURCES_DIR"] = Join-Path $WorkDir "resources"
    $Info.EnvironmentVariables["PYTHONUTF8"] = "1"
    $Info.EnvironmentVariables["PYTHONNOUSERSITE"] = "1"
    return $Info
}

$AppProc = $null
$SecondAppProc = $null
try {
    $AppPsi = New-StagedAppStartInfo -ExePath $StagedExe -WorkDir $StageDir -LogDir $AppSmokeLogs -DataDir $AppSmokeData -Wv2DataDir $AppSmokeWv2
    $AppProc = [System.Diagnostics.Process]::Start($AppPsi)
    $AppSw = [System.Diagnostics.Stopwatch]::StartNew()
    $ChildPyProcs = @()
    while ($AppSw.ElapsedMilliseconds -lt 20000) {
        if ($AppProc.HasExited) {
            $PanicPath = Join-Path $AppSmokeLogs "rust_panic.log"
            $PanicInfo = if (Test-Path $PanicPath) { Get-Content -Path $PanicPath -Raw } else { "<no rust_panic.log>" }
            throw "Staged FUSE.exe exited prematurely (code=$($AppProc.ExitCode)) during Job-Object smoke test. Panic log: $PanicInfo"
        }
        $ChildPyProcs = Get-StagedPythonProcesses -RootDir $StageDir
        if ($ChildPyProcs.Count -ge 1) { break }
        [void]$AppProc.WaitForExit(100)
    }
    if ($ChildPyProcs.Count -lt 1) {
        throw "Staged FUSE.exe did not spawn child python.exe sidecar under Job Object within 20s"
    }
    if (Test-Path (Join-Path $AppSmokeLogs "rust_panic.log")) {
        throw "Staged FUSE.exe recorded a panic in rust_panic.log during startup"
    }
    Write-Host "Staged FUSE.exe (PID=$($AppProc.Id)) spawned sidecar python.exe (PID=$($ChildPyProcs[0].Id)) under Win32 Job Object."

    # Verify tauri-plugin-single-instance exits a second FUSE.exe launch cleanly without spawning duplicate sidecars
    $SecondPsi = New-StagedAppStartInfo -ExePath $StagedExe -WorkDir $StageDir -LogDir $AppSmokeLogs -DataDir $AppSmokeData -Wv2DataDir $AppSmokeWv2
    $SecondAppProc = [System.Diagnostics.Process]::Start($SecondPsi)
    if (-not $SecondAppProc.WaitForExit(10000)) {
        throw "tauri-plugin-single-instance check failed: second FUSE.exe instance did not exit within 10s"
    }
    if ($AppProc.HasExited) {
        throw "Primary FUSE.exe exited unexpectedly when second single-instance launch occurred"
    }
    $ActivePyAfterSecond = Get-StagedPythonProcesses -RootDir $StageDir
    if ($ActivePyAfterSecond.Count -ne 1) {
        throw "Expected exactly 1 child python.exe after single-instance check, found $($ActivePyAfterSecond.Count)"
    }
    Write-Host "Single-instance guard verified: second FUSE.exe exited cleanly (code=$($SecondAppProc.ExitCode))."

    # Hard-terminate FUSE.exe to prove JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE leaves 0 orphan python.exe within 2s
    $AppProc.Kill()
    if (-not $AppProc.WaitForExit(5000)) {
        throw "Staged FUSE.exe did not terminate within 5s of Kill()"
    }
    $JobReapSw = [System.Diagnostics.Stopwatch]::StartNew()
    $SurvivingOrphans = Get-StagedPythonProcesses -RootDir $StageDir
    while ($SurvivingOrphans.Count -gt 0 -and $JobReapSw.ElapsedMilliseconds -lt 2000) {
        if ($SurvivingOrphans[0]) {
            try { [void]$SurvivingOrphans[0].WaitForExit(50) } catch {}
        }
        $SurvivingOrphans = Get-StagedPythonProcesses -RootDir $StageDir
    }
    if ($SurvivingOrphans.Count -gt 0) {
        $OrphanPids = ($SurvivingOrphans | ForEach-Object { $_.Id }) -join ", "
        throw "Win32 Job-Object smoke test failed: orphan python.exe PIDs ($OrphanPids) survived >2s after FUSE.exe termination"
    }
    Write-Host "Win32 Job-Object verified: 0 orphan python.exe processes ($($JobReapSw.ElapsedMilliseconds) ms)."
} finally {
    foreach ($P in @($SecondAppProc, $AppProc)) {
        if ($P -and -not $P.HasExited) {
            try { $P.Kill() } catch {}
            try { [void]$P.WaitForExit(2000) } catch {}
        }
        if ($P) { $P.Dispose() }
    }
    Get-StagedPythonProcesses -RootDir $StageDir | Stop-Process -Force -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process -Filter "Name = 'msedgewebview2.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine.IndexOf($AppSmokeWv2, [System.StringComparison]::OrdinalIgnoreCase) -ge 0 } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Remove-Item -Recurse -Force $AppSmokeDir -ErrorAction SilentlyContinue
}

if ($RunTauriDriver) {
    $TauriDriverCmd = Get-Command tauri-driver -ErrorAction SilentlyContinue
    $EdgeDriverCmd = Get-Command msedgedriver -ErrorAction SilentlyContinue
    if (-not $TauriDriverCmd -or -not $EdgeDriverCmd) {
        $MissingDrivers = @(
            if (-not $TauriDriverCmd) { "tauri-driver" }
            if (-not $EdgeDriverCmd) { "msedgedriver" }
        ) -join ", "
        throw "-RunTauriDriver requested, but missing on PATH: $MissingDrivers"
    } else {
        $WdSmokeDir = Join-Path $env:TEMP ("fuse-webdriver-smoke-" + [Guid]::NewGuid().ToString("N"))
        $WdLogs = Join-Path $WdSmokeDir "logs"
        $WdData = Join-Path $WdSmokeDir "data"
        $WdWv2 = Join-Path $WdSmokeDir "webview2"
        New-Item -ItemType Directory -Path $WdLogs, $WdData, $WdWv2 -Force | Out-Null

        $PortSock1 = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
        $PortSock2 = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
        $PortSock1.Start(); $WdPort = ([System.Net.IPEndPoint]$PortSock1.LocalEndpoint).Port; $PortSock1.Stop()
        $PortSock2.Start(); $NativePort = ([System.Net.IPEndPoint]$PortSock2.LocalEndpoint).Port; $PortSock2.Stop()

        $DriverPsi = New-Object System.Diagnostics.ProcessStartInfo
        $DriverPsi.FileName = $TauriDriverCmd.Source
        $DriverPsi.Arguments = "--port $WdPort --native-port $NativePort --native-driver `"$($EdgeDriverCmd.Source)`""
        $DriverPsi.WorkingDirectory = $StageDir
        $DriverPsi.UseShellExecute = $false
        $DriverPsi.CreateNoWindow = $true
        $DriverPsi.EnvironmentVariables["FUSE_LOG_DIR"] = $WdLogs
        $DriverPsi.EnvironmentVariables["FUSED_DATA_DIR"] = $WdData
        $DriverPsi.EnvironmentVariables["WEBVIEW2_USER_DATA_FOLDER"] = $WdWv2
        $DriverPsi.EnvironmentVariables["FUSE_RESOURCES_DIR"] = Join-Path $StageDir "resources"

        $DriverProc = [System.Diagnostics.Process]::Start($DriverPsi)
        $SessionId = $null
        try {
            $StatusSw = [System.Diagnostics.Stopwatch]::StartNew()
            $DriverReady = $false
            while ($StatusSw.ElapsedMilliseconds -lt 10000) {
                if ($DriverProc.HasExited) { throw "tauri-driver exited prematurely with code $($DriverProc.ExitCode)" }
                try {
                    $St = Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:$WdPort/status" -TimeoutSec 2
                    if ($St.value.ready -eq $true) { $DriverReady = $true; break }
                } catch {}
                [void]$DriverProc.WaitForExit(100)
            }
            if (-not $DriverReady) { throw "tauri-driver /status did not become ready within 10s" }

            $CapBody = @{
                capabilities = @{
                    alwaysMatch = @{
                        "tauri:options" = @{
                            application = $StagedExe
                        }
                    }
                }
            } | ConvertTo-Json -Depth 6
            $SessionResp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$WdPort/session" -ContentType "application/json" -Body $CapBody -TimeoutSec 30
            $SessionId = if ($SessionResp.value.sessionId) { $SessionResp.value.sessionId } else { $SessionResp.sessionId }
            if (-not $SessionId) { throw "W3C WebDriver POST /session did not return a sessionId" }

            $TitleResp = Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:$WdPort/session/$SessionId/title" -TimeoutSec 10
            if ($TitleResp.value -notmatch "FUSE") {
                throw "Unexpected WebDriver document title: '$($TitleResp.value)'"
            }

            $CspJs = @'
const done = arguments[arguments.length - 1];
(async () => {
  const resp = await fetch(window.location.href, { cache: 'no-store' });
  const headerCsp = resp.headers.get('content-security-policy') || '';
  const metaCsp = document.querySelector('meta[http-equiv="Content-Security-Policy"]')?.getAttribute('content') || '';
  const csp = headerCsp || metaCsp;
  const deadline = Date.now() + 10000;
  while (!(document.querySelector('#root')?.childElementCount > 0) && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 100));
  }
  const rootChildren = document.querySelector('#root')?.childElementCount || 0;
  let cspViolated = false;
  const onViolation = (e) => {
    const dir = e.effectiveDirective || e.violatedDirective || '';
    if (dir.startsWith('script-src')) { cspViolated = true; }
  };
  document.addEventListener('securitypolicyviolation', onViolation);
  window.__fuseCspInlineProbe = false;
  const probe = document.createElement('script');
  probe.textContent = 'window.__fuseCspInlineProbe = true;';
  document.head.appendChild(probe);
  for (let i = 0; i < 10 && !cspViolated; i++) {
    await new Promise((r) => setTimeout(r, 50));
  }
  probe.remove();
  document.removeEventListener('securitypolicyviolation', onViolation);
  const inlineExecuted = window.__fuseCspInlineProbe === true;
  delete window.__fuseCspInlineProbe;
  done({ ok: true, csp, source: headerCsp ? 'header' : (metaCsp ? 'meta' : 'none'), rootChildren, inlineExecuted, cspViolated });
})().catch((e) => done({ ok: false, error: String(e) }));
'@
            $CspScript = @{
                script = $CspJs
                args   = @()
            } | ConvertTo-Json -Compress
            $CspResp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$WdPort/session/$SessionId/execute/async" -ContentType "application/json" -Body $CspScript -TimeoutSec 25
            if (-not $CspResp.value.ok) {
                throw "W3C CSP/mount probe failed: $($CspResp.value.error)"
            }
            $CspHeader = [string]$CspResp.value.csp
            foreach ($RequiredDirective in @("default-src\s+'self'", "script-src\s+'self'", "frame-src\s+http://127\.0\.0\.1:\*")) {
                if ($CspHeader -notmatch $RequiredDirective) {
                    throw "W3C CSP check failed (source=$($CspResp.value.source)); missing '$RequiredDirective' in: '$CspHeader'"
                }
            }
            if ([int]$CspResp.value.rootChildren -le 0) {
                throw "W3C UI mount check failed: #root remained empty after 10s"
            }
            if ($CspResp.value.inlineExecuted -ne $false -or $CspResp.value.cspViolated -ne $true) {
                throw "W3C CSP inline-script enforcement check failed: inlineExecuted=$($CspResp.value.inlineExecuted), cspViolated=$($CspResp.value.cspViolated)"
            }

            $IpcScript = @{
                script = "const done = arguments[arguments.length - 1]; window.__TAURI_INTERNALS__.invoke('get_engine_endpoint').then((ep) => done({ ok: true, port: ep.port, pid: ep.pid, token: ep.token || '', tokenLen: (ep.token || '').length })).catch((e) => done({ ok: false, error: String(e) }));"
                args   = @()
            } | ConvertTo-Json -Compress
            $IpcResp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$WdPort/session/$SessionId/execute/async" -ContentType "application/json" -Body $IpcScript -TimeoutSec 15
            $InitialPort = [int]$IpcResp.value.port
            $InitialPid = [int]$IpcResp.value.pid
            $InitialToken = [string]$IpcResp.value.token
            if (-not $IpcResp.value.ok -or $InitialPort -le 0 -or $InitialPid -le 0 -or [int]$IpcResp.value.tokenLen -ne 64 -or $InitialToken -notmatch '^[0-9a-f]{64}$') {
                throw "getEngineEndpoint IPC check failed under tauri-driver: $($IpcResp.value | ConvertTo-Json -Compress)"
            }

            # (a) Verify export_diagnostics_bundle IPC creates .zip with manifest.json and scrubs tokens/Users paths
            $WdCanaryUser = "WdCanarySupportUser"
            [System.IO.File]::WriteAllText(
                (Join-Path $WdLogs "rust_panic.log"),
                "panic at C:\Users\$WdCanaryUser\FUSE\src\main.rs Authorization: Bearer $InitialToken`n",
                (New-Object System.Text.UTF8Encoding($false))
            )
            $WdBundleZip = Join-Path $WdSmokeDir "wd_diagnostics_bundle.zip"
            $DiagScript = @{
                script = "const outputPath = arguments[0]; const done = arguments[arguments.length - 1]; window.__TAURI_INTERNALS__.invoke('export_diagnostics_bundle', { outputPath }).then((savedPath) => done({ ok: true, savedPath })).catch((e) => done({ ok: false, error: String(e) }));"
                args   = @($WdBundleZip)
            } | ConvertTo-Json -Compress
            $DiagResp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$WdPort/session/$SessionId/execute/async" -ContentType "application/json" -Body $DiagScript -TimeoutSec 30
            if (-not $DiagResp.value.ok -or -not (Test-Path $WdBundleZip -PathType Leaf)) {
                throw "export_diagnostics_bundle IPC failed under tauri-driver: $($DiagResp.value | ConvertTo-Json -Compress)"
            }
            $DiagVerifyPy = @'
import json, re, sys, zipfile

zip_path, token, canary_user = sys.argv[1], sys.argv[2], sys.argv[3]
with zipfile.ZipFile(zip_path, "r") as zf:
    entries = {n: zf.read(n).decode("utf-8", "replace") for n in zf.namelist()}
if "manifest.json" not in entries:
    raise SystemExit("manifest.json missing from diagnostics bundle")
mf = json.loads(entries["manifest.json"])
if mf.get("engine_reachable") is not True:
    raise SystemExit(f"Expected engine_reachable=True in manifest.json, got: {mf}")
if "engine_diagnostics_snapshot.json" not in entries:
    raise SystemExit("engine_diagnostics_snapshot.json missing from diagnostics bundle")
for name, body in entries.items():
    if token in body:
        raise SystemExit(f"Raw sidecar token leaked in {name}")
    if canary_user in body:
        raise SystemExit(f"Canary Windows username leaked in {name}")
    if re.search(r"(?i)\bbearer +[0-9a-f]{16,}\b", body):
        raise SystemExit(f"Unredacted Bearer token leaked in {name}")
    scrubbed = re.sub(r"(?i)[a-z]:(?:\\\\|\\|/)users(?:\\\\|\\|/)<redacted_user>", "", body)
    if re.search(r"(?i)[a-z]:(?:\\\\|\\|/)users(?:\\\\|\\|/)", scrubbed):
        raise SystemExit(f"Unredacted Users path leaked in {name}")
'@
            $DiagVerifyPy | & $EmbedPy - $WdBundleZip $InitialToken $WdCanaryUser
            if ($LASTEXITCODE -ne 0) {
                throw "WebDriver diagnostics bundle PII verification failed on $WdBundleZip"
            }

            # (b) Kill child python.exe sidecar PID, invoke restart_engine IPC, and verify fresh PID + rotated token + /api/v1/health 200 OK inside Win32 Job Object
            Stop-Process -Id $InitialPid -Force -ErrorAction Stop
            $KillSw = [System.Diagnostics.Stopwatch]::StartNew()
            while ((Get-Process -Id $InitialPid -ErrorAction SilentlyContinue) -and $KillSw.ElapsedMilliseconds -lt 5000) {
                Start-Sleep -Milliseconds 50
            }
            if (Get-Process -Id $InitialPid -ErrorAction SilentlyContinue) {
                throw "Child python.exe sidecar (PID=$InitialPid) did not terminate within 5s"
            }

            $RestartScript = @{
                script = "const done = arguments[arguments.length - 1]; window.__TAURI_INTERNALS__.invoke('restart_engine').then((ep) => done({ ok: true, port: ep.port, pid: ep.pid, token: ep.token || '', tokenLen: (ep.token || '').length })).catch((e) => done({ ok: false, error: String(e) }));"
                args   = @()
            } | ConvertTo-Json -Compress
            $RestartResp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$WdPort/session/$SessionId/execute/async" -ContentType "application/json" -Body $RestartScript -TimeoutSec 30
            $RestartedPort = [int]$RestartResp.value.port
            $RestartedPid = [int]$RestartResp.value.pid
            $RestartedToken = [string]$RestartResp.value.token
            if (-not $RestartResp.value.ok -or $RestartedPort -le 0 -or $RestartedPid -le 0 -or $RestartedPid -eq $InitialPid -or [int]$RestartResp.value.tokenLen -ne 64 -or $RestartedToken -notmatch '^[0-9a-f]{64}$' -or $RestartedToken -eq $InitialToken) {
                throw "restart_engine IPC check failed under tauri-driver: $($RestartResp.value | ConvertTo-Json -Compress)"
            }
            $HealthHttp = Invoke-WebRequest -Method Get -Uri "http://127.0.0.1:$RestartedPort/api/v1/health" -UseBasicParsing -TimeoutSec 10
            if ([int]$HealthHttp.StatusCode -ne 200) {
                throw "Restarted engine /api/v1/health expected 200 OK, got $($HealthHttp.StatusCode)"
            }
            if (Get-Process -Id $InitialPid -ErrorAction SilentlyContinue) {
                throw "Old sidecar python.exe PID $InitialPid survived after restart_engine"
            }
            $ActiveStagedPy = Get-StagedPythonProcesses -RootDir $StageDir
            if ($ActiveStagedPy.Count -ne 1 -or [int]$ActiveStagedPy[0].Id -ne $RestartedPid) {
                $FoundIds = ($ActiveStagedPy | ForEach-Object { $_.Id }) -join ", "
                throw "Expected exactly 1 staged python.exe matching restarted PID $RestartedPid, found: [$FoundIds]"
            }

            Invoke-RestMethod -Method Delete -Uri "http://127.0.0.1:$WdPort/session/$SessionId" -TimeoutSec 5 | Out-Null
            $SessionId = $null
            Get-Process -Name "FUSE" -ErrorAction SilentlyContinue |
                Where-Object { $_.Path -and $_.Path.StartsWith($StageDir, [System.StringComparison]::OrdinalIgnoreCase) } |
                Stop-Process -Force -ErrorAction SilentlyContinue
            $WdReapSw = [System.Diagnostics.Stopwatch]::StartNew()
            $WdOrphans = Get-StagedPythonProcesses -RootDir $StageDir
            while ($WdOrphans.Count -gt 0 -and $WdReapSw.ElapsedMilliseconds -lt 2000) {
                if ($WdOrphans[0]) {
                    try { [void]$WdOrphans[0].WaitForExit(50) } catch {}
                }
                $WdOrphans = Get-StagedPythonProcesses -RootDir $StageDir
            }
            if ($WdOrphans.Count -gt 0) {
                $WdOrphanPids = ($WdOrphans | ForEach-Object { $_.Id }) -join ", "
                throw "Restarted sidecar escaped Win32 Job Object: orphan python.exe PIDs ($WdOrphanPids) survived >2s after FUSE.exe exit"
            }
            Write-Host "tauri-driver W3C WebDriver verified title, CSP & #root mount, getEngineEndpoint, export_diagnostics_bundle PII scrubbing, and restart_engine Job-Object recovery."
        } finally {
            if ($SessionId) {
                try { Invoke-RestMethod -Method Delete -Uri "http://127.0.0.1:$WdPort/session/$SessionId" -TimeoutSec 5 | Out-Null } catch {}
            }
            if ($DriverProc -and -not $DriverProc.HasExited) {
                try { $DriverProc.Kill() } catch {}
                try { [void]$DriverProc.WaitForExit(2000) } catch {}
            }
            if ($DriverProc) { $DriverProc.Dispose() }
            Get-StagedPythonProcesses -RootDir $StageDir | Stop-Process -Force -ErrorAction SilentlyContinue
            Get-CimInstance Win32_Process -Filter "Name = 'msedgewebview2.exe'" -ErrorAction SilentlyContinue |
                Where-Object { $_.CommandLine -and $_.CommandLine.IndexOf($WdWv2, [System.StringComparison]::OrdinalIgnoreCase) -ge 0 } |
                ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Remove-Item -Recurse -Force $WdSmokeDir -ErrorAction SilentlyContinue
        }
    }
}

$ZipPath = Join-Path $ResolvedDist "FUSE-win-x64.zip"
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
$ZipBuilderPy = if (Test-Path $EmbedPy) { $EmbedPy } else { $VenvPy }
$ZipScript = @'
import os, pathlib, subprocess, sys, time, zipfile

stage_dir = pathlib.Path(sys.argv[1]).resolve()
zip_path = pathlib.Path(sys.argv[2]).resolve()
project_root = pathlib.Path(sys.argv[3]).resolve()
sde = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
if sde.isascii() and sde.isdigit():
    epoch = int(sde)
else:
    proc = subprocess.run(["git", "-C", str(project_root), "log", "-1", "--format=%ct"], capture_output=True, text=True, check=False)
    ts = proc.stdout.strip()
    epoch = int(ts) if proc.returncode == 0 and ts.isascii() and ts.isdigit() else int(time.time())
dt = time.gmtime(max(epoch, 315532800))[:6]
files = sorted((p for p in stage_dir.rglob("*") if p.is_file()), key=lambda p: p.relative_to(stage_dir).as_posix())
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in files:
        rel = f"FUSE/{p.relative_to(stage_dir).as_posix()}"
        zi = zipfile.ZipInfo(filename=rel, date_time=dt)
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o100644 << 16
        zf.writestr(zi, p.read_bytes())
'@
$ZipScript | & $ZipBuilderPy - $StageDir $ZipPath $ProjectRoot
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $ZipPath)) { throw "Deterministic zipfile archive creation failed" }
if ((Get-Item -Path $ZipPath).Length -gt 250MB) {
    throw "NFR-D3 violation: $ZipPath exceeds 250 MB ceiling ($((Get-Item -Path $ZipPath).Length) bytes)"
}
$ZipSha256 = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLower()
[System.IO.File]::WriteAllText("$ZipPath.sha256", "$ZipSha256  FUSE-win-x64.zip`n", (New-Object System.Text.UTF8Encoding($false)))
