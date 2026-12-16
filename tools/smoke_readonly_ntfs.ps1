# Read-Only Program Files NTFS ACL Smoke Test for FUSE (0.7-02)
[CmdletBinding()]
param(
    [string]$StageDir = "dist\FUSE"
)
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false

$HelpersPath = Join-Path $PSScriptRoot "portable_helpers.ps1"
if (Test-Path -LiteralPath $HelpersPath -PathType Leaf) {
    . $HelpersPath
} else {
    function Invoke-NativeAllowStderr([scriptblock]$Command) {
        $prev = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try { & $Command } finally { $ErrorActionPreference = $prev }
    }
    function Resolve-LongPath([string]$Path) {
        $full = [System.IO.Path]::GetFullPath($Path)
        if ($IsWindows -or $env:OS -eq "Windows_NT") {
            if (-not ("FuseWin32Path" -as [type])) {
                Add-Type -TypeDefinition '
    using System;
    using System.Runtime.InteropServices;
    using System.Text;
    public static class FuseWin32Path {
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern uint GetLongPathNameW(string lpszShortPath, StringBuilder lpszLongPath, uint cchBuffer);

        public static string ToLongPath(string path) {
            var sb = new StringBuilder(32768);
            uint len = GetLongPathNameW(path, sb, (uint)sb.Capacity);
            return (len > 0 && len < sb.Capacity) ? sb.ToString() : path;
        }
    }
    '
            }
            return [FuseWin32Path]::ToLongPath($full)
        }
        return $full
    }
    function Get-NormalizedDirPrefix([string]$RootDir) {
        return (Resolve-LongPath -Path $RootDir).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
    }
    function Get-StagedProcesses([string]$RootDir, [string[]]$Names = @("python")) {
        $prefix = Get-NormalizedDirPrefix -RootDir $RootDir
        return @(
            Get-Process -Name $Names -ErrorAction SilentlyContinue |
                Where-Object { $_.Path -and (Resolve-LongPath -Path $_.Path).StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase) }
        )
    }
    function Stop-StagedProcesses([string]$RootDir, [string[]]$Names = @("FUSE", "python")) {
        Get-StagedProcesses -RootDir $RootDir -Names $Names | Stop-Process -Force -ErrorAction SilentlyContinue
    }
    function Stop-ScopedWebView2Processes([string]$Wv2DataDir) {
        if ([string]::IsNullOrWhiteSpace($Wv2DataDir)) { return }
        $longDir = Resolve-LongPath -Path $Wv2DataDir
        Get-CimInstance Win32_Process -Filter "Name = 'msedgewebview2.exe'" -ErrorAction SilentlyContinue |
            Where-Object {
                $_.CommandLine -and (
                    $_.CommandLine.IndexOf($Wv2DataDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0 -or
                    $_.CommandLine.IndexOf($longDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0
                )
            } |
            ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    }
}

function Get-DirectorySnapshot([string]$RootDir) {
    $rootFull = [System.IO.Path]::GetFullPath($RootDir).TrimEnd('\', '/')
    $snap = @{}
    foreach ($item in (Get-ChildItem -LiteralPath $rootFull -Recurse -Force -File)) {
        $rel = $item.FullName.Substring($rootFull.Length).TrimStart('\', '/')
        $snap[$rel] = "{0}|{1}" -f $item.Length, $item.LastWriteTimeUtc.Ticks
    }
    return $snap
}

function Assert-SnapshotsIdentical([hashtable]$Before, [hashtable]$After, [string]$Label) {
    $added = @($After.Keys | Where-Object { -not $Before.ContainsKey($_) })
    $removed = @($Before.Keys | Where-Object { -not $After.ContainsKey($_) })
    $modified = @($Before.Keys | Where-Object { $After.ContainsKey($_) -and $Before[$_] -ne $After[$_] })
    if ($added.Count -gt 0 -or $removed.Count -gt 0 -or $modified.Count -gt 0) {
        throw "Read-only NTFS violation in ${Label}: added=[$($added -join ', ')] removed=[$($removed -join ', ')] modified=[$($modified -join ', ')]"
    }
}

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ResolvedStageDir = if ([System.IO.Path]::IsPathRooted($StageDir)) {
    [System.IO.Path]::GetFullPath($StageDir)
} else {
    [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot $StageDir))
}

if (-not (Test-Path -LiteralPath $ResolvedStageDir -PathType Container)) {
    throw "StageDir not found: $ResolvedStageDir"
}
foreach ($req in @("FUSE.exe", "python\python.exe", "resources")) {
    if (-not (Test-Path -LiteralPath (Join-Path $ResolvedStageDir $req))) {
        throw "StageDir '$ResolvedStageDir' missing required entry '$req'"
    }
}

$RunId = [Guid]::NewGuid().ToString("N").Substring(0, 12)
$TempRoot = Resolve-LongPath -Path $env:TEMP
$InstallDir = Join-Path $TempRoot "fuse-ro-install-$RunId"
$ExternalDir = Join-Path $TempRoot "fuse-ro-userstate-$RunId"
$SidecarLogs = Join-Path $ExternalDir "sidecar-logs"
$SidecarData = Join-Path $ExternalDir "sidecar-data"
$ExternalLogs = Join-Path $ExternalDir "logs"
$ExternalData = Join-Path $ExternalDir "data"
$ExternalWv2 = Join-Path $ExternalDir "webview2"
$UserSid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value

New-Item -ItemType Directory -Path $InstallDir, $SidecarLogs, $SidecarData, $ExternalLogs, $ExternalData, $ExternalWv2 -Force | Out-Null

$AclApplied = $false
$SidecarProc = $null
$AppProc = $null

try {
    Copy-Item -Path (Join-Path $ResolvedStageDir "*") -Destination $InstallDir -Recurse -Force
    $PortableFlag = Join-Path $InstallDir "portable.flag"
    if (Test-Path -LiteralPath $PortableFlag) {
        Remove-Item -LiteralPath $PortableFlag -Force
    }

    $InstallExe = Join-Path $InstallDir "FUSE.exe"
    $InstallPy = Join-Path $InstallDir "python\python.exe"
    $InstallRes = Join-Path $InstallDir "resources"
    $BeforeSnapshot = Get-DirectorySnapshot -RootDir $InstallDir

    Invoke-NativeAllowStderr {
        & icacls.exe $InstallDir /inheritance:r /grant:r "*${UserSid}:(OI)(CI)(RX)" "*S-1-15-2-1:(OI)(CI)(RX)" "NT AUTHORITY\SYSTEM:(OI)(CI)(F)" /deny "*${UserSid}:(OI)(CI)(WD,AD,WEA,WA,DC)" /C /Q | Out-Null
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to apply read-only NTFS ACL to $InstallDir (icacls exit=$LASTEXITCODE)"
    }
    $AclApplied = $true

    # Prove the read-only NTFS lock rejects writes in both root and nested dirs before running FUSE binaries.
    foreach ($canaryPath in @((Join-Path $InstallDir ".ro_canary"), (Join-Path $InstallDir "python\.ro_canary"))) {
        $canaryBlocked = $false
        try {
            [System.IO.File]::WriteAllText($canaryPath, "blocked")
        } catch [System.UnauthorizedAccessException] {
            $canaryBlocked = $true
        }
        if (-not $canaryBlocked) {
            $aclDump = (& icacls.exe $InstallDir | Out-String).Trim()
            throw "Read-only NTFS ACL verification failed: canary write succeeded at $canaryPath`n$aclDump"
        }
    }
    Write-Host "Applied and verified read-only NTFS ACL on simulated Program Files dir: $InstallDir"

    # 1. Sidecar smoke test under read-only NTFS install dir with PYTHONDONTWRITEBYTECODE=1.
    $SmokeToken = [Guid]::NewGuid().ToString("N")
    $SidecarPsi = New-Object System.Diagnostics.ProcessStartInfo
    $SidecarPsi.FileName = $InstallPy
    $SidecarPsi.Arguments = "-m fused_engine --port 0"
    $SidecarPsi.WorkingDirectory = $InstallDir
    $SidecarPsi.UseShellExecute = $false
    $SidecarPsi.CreateNoWindow = $true
    $SidecarPsi.RedirectStandardOutput = $true
    $SidecarPsi.RedirectStandardError = $true
    $SidecarPsi.EnvironmentVariables["FUSED_TOKEN"] = $SmokeToken
    $SidecarPsi.EnvironmentVariables["FUSED_APPDIR"] = $InstallDir
    $SidecarPsi.EnvironmentVariables["FUSE_RESOURCES_DIR"] = $InstallRes
    $SidecarPsi.EnvironmentVariables["FUSE_LOG_DIR"] = $SidecarLogs
    $SidecarPsi.EnvironmentVariables["FUSED_DATA_DIR"] = $SidecarData
    $SidecarPsi.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1"
    $SidecarPsi.EnvironmentVariables["PYTHONUTF8"] = "1"
    $SidecarPsi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1"
    $SidecarPsi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1"

    $SidecarProc = [System.Diagnostics.Process]::Start($SidecarPsi)
    $ErrTask = $SidecarProc.StandardError.ReadToEndAsync()
    $Sw = [System.Diagnostics.Stopwatch]::StartNew()
    $ReadyPort = $null
    while ($Sw.ElapsedMilliseconds -lt 15000) {
        $Rem = [int](15000 - $Sw.ElapsedMilliseconds)
        if ($Rem -le 0) { break }
        $LineTask = $SidecarProc.StandardOutput.ReadLineAsync()
        if (-not $LineTask.Wait($Rem)) { break }
        $Line = $LineTask.Result
        if ($null -eq $Line) { break }
        if ($Line.Trim() -match '^FUSED_READY\s+(.+)$') {
            $ReadyPort = [int](($Matches[1] | ConvertFrom-Json).port)
            break
        }
    }
    if (-not $ReadyPort) {
        $ErrText = if ($ErrTask.Wait(500)) { $ErrTask.Result } else { "" }
        throw "Read-only NTFS sidecar failed to emit FUSED_READY within 15s. Stderr: $ErrText"
    }
    $null = $SidecarProc.StandardOutput.ReadToEndAsync()

    $Headers = @{ Authorization = "Bearer $SmokeToken" }
    $Datasets = Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:$ReadyPort/api/v1/projects/datasets" -Headers $Headers -TimeoutSec 20
    if (-not $Datasets) {
        throw "Read-only NTFS sidecar returned empty response for /api/v1/projects/datasets"
    }
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$ReadyPort/api/v1/system/shutdown" -Headers $Headers -TimeoutSec 5 | Out-Null
    if (-not $SidecarProc.WaitForExit(5000)) {
        throw "Read-only NTFS sidecar did not exit within 5s after /api/v1/system/shutdown"
    }
    if ($SidecarProc.ExitCode -ne 0) {
        $ErrText = if ($ErrTask.Wait(500)) { $ErrTask.Result } else { "" }
        throw "Read-only NTFS sidecar exited with code $($SidecarProc.ExitCode). Stderr: $ErrText"
    }
    $OrphanPyAfterSidecar = Get-StagedProcesses -RootDir $InstallDir -Names @("python")
    if ($OrphanPyAfterSidecar.Count -gt 0) {
        throw "Read-only NTFS sidecar left orphan python.exe processes in $InstallDir"
    }
    Write-Host "Read-only NTFS sidecar verified: FUSED_READY (port=$ReadyPort), /api/v1/projects/datasets, clean exit."

    # 2. Desktop FUSE.exe smoke test under read-only NTFS install dir (zero portable.flag).
    # Intentionally strip PYTHONDONTWRITEBYTECODE so Rust Supervisor proves it enforces zero bytecode writes on its own.
    $AppPsi = New-Object System.Diagnostics.ProcessStartInfo
    $AppPsi.FileName = $InstallExe
    $AppPsi.WorkingDirectory = $InstallDir
    $AppPsi.UseShellExecute = $false
    $AppPsi.CreateNoWindow = $true
    $AppPsi.EnvironmentVariables["FUSE_LOG_DIR"] = $ExternalLogs
    $AppPsi.EnvironmentVariables["FUSED_DATA_DIR"] = $ExternalData
    $AppPsi.EnvironmentVariables["WEBVIEW2_USER_DATA_FOLDER"] = $ExternalWv2
    $AppPsi.EnvironmentVariables["FUSE_RESOURCES_DIR"] = $InstallRes
    $AppPsi.EnvironmentVariables["FUSE_NONINTERACTIVE"] = "1"
    $AppPsi.EnvironmentVariables.Remove("PYTHONDONTWRITEBYTECODE")
    $AppPsi.EnvironmentVariables["PYTHONUTF8"] = "1"
    $AppPsi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1"

    $AppProc = [System.Diagnostics.Process]::Start($AppPsi)
    $AppSw = [System.Diagnostics.Stopwatch]::StartNew()
    $ChildPy = @()
    while ($AppSw.ElapsedMilliseconds -lt 45000) {
        if ($AppProc.HasExited) {
            $ErrLogPath = Join-Path $ExternalLogs "startup_error.log"
            $PanicLogPath = Join-Path $ExternalLogs "rust_panic.log"
            $ErrLog = if (Test-Path -LiteralPath $ErrLogPath) { Get-Content -LiteralPath $ErrLogPath -Raw } else { "<none>" }
            $PanicLog = if (Test-Path -LiteralPath $PanicLogPath) { Get-Content -LiteralPath $PanicLogPath -Raw } else { "<none>" }
            throw "FUSE.exe exited prematurely (code=$($AppProc.ExitCode)) under read-only NTFS. startup_error.log=$ErrLog rust_panic.log=$PanicLog"
        }
        $ChildPy = Get-StagedProcesses -RootDir $InstallDir -Names @("python")
        if ($ChildPy.Count -ge 1) { break }
        [void]$AppProc.WaitForExit(100)
    }
    if ($ChildPy.Count -lt 1) {
        $ErrLogPath = Join-Path $ExternalLogs "startup_error.log"
        $PanicLogPath = Join-Path $ExternalLogs "rust_panic.log"
        $ErrLog = if (Test-Path -LiteralPath $ErrLogPath) { Get-Content -LiteralPath $ErrLogPath -Raw } else { "<none>" }
        $PanicLog = if (Test-Path -LiteralPath $PanicLogPath) { Get-Content -LiteralPath $PanicLogPath -Raw } else { "<none>" }
        $ExpectedPrefix = Get-NormalizedDirPrefix -RootDir $InstallDir
        $LivePy = @(Get-Process -Name "python" -ErrorAction SilentlyContinue | ForEach-Object { "$($_.Id):$($_.Path)" }) -join '; '
        $LogList = @(Get-ChildItem -LiteralPath $ExternalLogs -Force -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name) -join ', '
        throw "FUSE.exe (PID=$($AppProc.Id), HasExited=$($AppProc.HasExited)) did not spawn sidecar python.exe within 45s under read-only NTFS. expected_prefix=$ExpectedPrefix live_python=[$LivePy] external_logs=[$LogList] startup_error.log=$ErrLog rust_panic.log=$PanicLog"
    }
    if (Test-Path -LiteralPath (Join-Path $ExternalLogs "rust_panic.log")) {
        throw "FUSE.exe recorded a panic in rust_panic.log under read-only NTFS"
    }

    $AppProc.Kill()
    if (-not $AppProc.WaitForExit(5000)) {
        throw "FUSE.exe did not exit within 5s of termination"
    }
    $ReapSw = [System.Diagnostics.Stopwatch]::StartNew()
    $Orphans = Get-StagedProcesses -RootDir $InstallDir -Names @("python")
    while ($Orphans.Count -gt 0 -and $ReapSw.ElapsedMilliseconds -lt 2000) {
        try { [void]$Orphans[0].WaitForExit(50) } catch {}
        $Orphans = Get-StagedProcesses -RootDir $InstallDir -Names @("python")
    }
    if ($Orphans.Count -gt 0) {
        throw "Orphan python.exe processes survived after FUSE.exe exit under read-only NTFS"
    }

    # 3. Verify zero writes inside read-only install directory and non-empty state in external user dirs.
    $AfterSnapshot = Get-DirectorySnapshot -RootDir $InstallDir
    Assert-SnapshotsIdentical -Before $BeforeSnapshot -After $AfterSnapshot -Label $InstallDir

    $ExternalFiles = @(Get-ChildItem -LiteralPath $ExternalDir -Recurse -File -Force | Where-Object { $_.Length -gt 0 })
    if ($ExternalFiles.Count -lt 1) {
        throw "Expected non-empty logs/state files in external user directories ($ExternalDir), found none"
    }
    $LogFiles = @(Get-ChildItem -LiteralPath $ExternalLogs -Recurse -File -Force | Where-Object { $_.Length -gt 0 })
    if ($LogFiles.Count -lt 1) {
        throw "Expected non-empty log files in external FUSE_LOG_DIR ($ExternalLogs), found none"
    }
    Write-Host "Read-only NTFS smoke test PASSED: 0 writes inside $InstallDir, $($ExternalFiles.Count) state/log file(s) written strictly to external user dirs."
} finally {
    foreach ($p in @($AppProc, $SidecarProc)) {
        if ($p -and -not $p.HasExited) {
            try { $p.Kill() } catch {}
            try { [void]$p.WaitForExit(2000) } catch {}
        }
        if ($p) { $p.Dispose() }
    }
    Stop-StagedProcesses -RootDir $InstallDir -Names @("FUSE", "python")
    Stop-ScopedWebView2Processes -Wv2DataDir $ExternalWv2
    if ($AclApplied -and (Test-Path -LiteralPath $InstallDir)) {
        Invoke-NativeAllowStderr { & icacls.exe $InstallDir /remove:d "*$UserSid" /T /C /Q | Out-Null }
        Invoke-NativeAllowStderr { & icacls.exe $InstallDir /inheritance:e /C /Q | Out-Null }
        Invoke-NativeAllowStderr { & icacls.exe $InstallDir /reset /T /C /Q | Out-Null }
    }
    Remove-Item -LiteralPath $InstallDir -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $ExternalDir -Recurse -Force -ErrorAction SilentlyContinue
}
