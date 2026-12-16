# Shared supply-chain verification, staged-process cleanup, smoke-test, and zip helpers for build_portable.ps1.
$PSNativeCommandUseErrorActionPreference = $false

function Invoke-NativeAllowStderr([scriptblock]$Command) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Command } finally { $ErrorActionPreference = $prev }
}

function Assert-FileSha256([string]$Path, [string]$ExpectedSha256, [string]$Label) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Missing resource: $Label"
    }
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $ExpectedSha256.ToLower()) {
        throw "SHA-256 mismatch: $Label"
    }
}

function Read-StrictPinsManifest([string]$PinsPath) {
    if (-not (Test-Path -LiteralPath $PinsPath -PathType Leaf)) {
        throw "Missing tools/pins.toml"
    }
    $repoRoot = (Resolve-Path (Join-Path (Split-Path -Parent $PinsPath) "..")).Path
    $venvPy = Join-Path $repoRoot "engine\.venv\Scripts\python.exe"
    $pyScript = @'
import json, re, sys, tomllib
from pathlib import Path

pins = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sha_re = re.compile(r"^[0-9a-fA-F]{64}$")
allowed_top = {"schema_version", "runtime", "duckdb_extensions", "labelling_tool", "datasets", "libraries"}
extra_top = sorted(set(pins) - allowed_top)
if extra_top:
    raise SystemExit(f"Unknown top-level key(s) in pins.toml: {extra_top}")
schema_v = pins.get("schema_version")
if not isinstance(schema_v, str) or not schema_v.strip():
    raise SystemExit("Missing schema_version in tools/pins.toml")
rt = pins.get("runtime")
if not isinstance(rt, dict):
    raise SystemExit("Missing [runtime] in tools/pins.toml")
py_ver = rt.get("python_version")
py_url = rt.get("python_embed_url")
py_sha = rt.get("python_embed_sha256")
if not isinstance(py_ver, str) or not py_ver.strip():
    raise SystemExit("Missing python_version in tools/pins.toml")
if not isinstance(py_url, str) or not py_url.startswith("https://"):
    raise SystemExit("Invalid python_embed_url in tools/pins.toml")
if not isinstance(py_sha, str) or not sha_re.fullmatch(py_sha):
    raise SystemExit("Invalid python_embed_sha256 in tools/pins.toml")
meta_keys = {
    "duckdb_extensions": {"version", "platform"},
    "labelling_tool": set(),
    "datasets": {"encoding", "compression", "compression_level", "row_group_size"},
    "libraries": set(),
}
pinned_files = {}
for sec, allowed_meta in meta_keys.items():
    tbl = pins.get(sec)
    if not isinstance(tbl, dict):
        raise SystemExit(f"Missing [{sec}] in tools/pins.toml")
    sec_count = 0
    for k, v in tbl.items():
        if k in allowed_meta:
            continue
        if not isinstance(k, str) or not k.startswith("resources/"):
            raise SystemExit(f"Malformed pin key {k!r} in [{sec}]")
        if not isinstance(v, str) or not sha_re.fullmatch(v):
            raise SystemExit(f"Invalid SHA-256 for {k!r} in [{sec}]")
        if k in pinned_files:
            raise SystemExit(f"Duplicate resource pin {k!r}")
        pinned_files[k] = v.lower()
        sec_count += 1
    if sec_count == 0:
        raise SystemExit(f"Empty resource section [{sec}] in tools/pins.toml")
print(json.dumps({
    "SchemaVersion": schema_v,
    "PythonVersion": py_ver,
    "PythonEmbedUrl": py_url,
    "PythonEmbedSha256": py_sha.lower(),
    "PinnedFiles": pinned_files,
}))
'@
    $rawJson = if (Test-Path -LiteralPath $venvPy -PathType Leaf) {
        Invoke-NativeAllowStderr { $pyScript | & $venvPy - $PinsPath } | Out-String
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        Invoke-NativeAllowStderr { $pyScript | & python - $PinsPath } | Out-String
    } else {
        Invoke-NativeAllowStderr { $pyScript | & uv run --frozen --offline --directory (Join-Path $repoRoot "engine") python - $PinsPath } | Out-String
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to parse $PinsPath via Python tomllib: $($rawJson.Trim())"
    }
    $parsed = $rawJson | ConvertFrom-Json
    $pinnedFiles = [ordered]@{}
    foreach ($prop in $parsed.PinnedFiles.PSObject.Properties) {
        $pinnedFiles[$prop.Name] = [string]$prop.Value
    }
    return [PSCustomObject]@{
        SchemaVersion     = [string]$parsed.SchemaVersion
        PythonVersion     = [string]$parsed.PythonVersion
        PythonEmbedUrl    = [string]$parsed.PythonEmbedUrl
        PythonEmbedSha256 = [string]$parsed.PythonEmbedSha256
        PinnedFiles       = $pinnedFiles
    }
}

function Assert-PinnedResources([string]$ProjectRoot, [System.Collections.IDictionary]$PinnedFiles) {
    foreach ($entry in $PinnedFiles.GetEnumerator()) {
        $full = Join-Path $ProjectRoot ($entry.Key -replace '/', '\')
        Assert-FileSha256 -Path $full -ExpectedSha256 $entry.Value -Label $entry.Key
    }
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

function Get-StagedPythonProcesses([string]$RootDir) {
    return Get-StagedProcesses -RootDir $RootDir -Names @("python")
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
    $Info.EnvironmentVariables["FUSE_NONINTERACTIVE"] = "1"
    $Info.EnvironmentVariables["PYTHONUTF8"] = "1"
    $Info.EnvironmentVariables["PYTHONNOUSERSITE"] = "1"
    return $Info
}

function Invoke-SidecarSmokeTest([string]$EmbedPy, [string]$StageDir) {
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
    $Psi.EnvironmentVariables["FUSED_APPDIR"] = $StageDir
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
        $Orphans = Get-StagedPythonProcesses -RootDir $StageDir
        if ($Orphans.Count -gt 0) { throw "Smoke test left orphan python processes in $StageDir" }
    } finally {
        if ($Proc -and -not $Proc.HasExited) {
            try { $Proc.Kill() } catch {}
            try { $Proc.WaitForExit(2000) | Out-Null } catch {}
        }
        if ($Proc) { $Proc.Dispose() }
        Remove-Item -Recurse -Force $SmokeLogDir -ErrorAction SilentlyContinue
    }
}

function Invoke-DesktopJobObjectSmokeTest([string]$StagedExe, [string]$StageDir) {
    $AppSmokeDir = Join-Path $env:TEMP ("fuse-desktop-smoke-" + [Guid]::NewGuid().ToString("N"))
    $AppSmokeLogs = Join-Path $AppSmokeDir "logs"
    $AppSmokeData = Join-Path $AppSmokeDir "data"
    $AppSmokeWv2 = Join-Path $AppSmokeDir "webview2"
    New-Item -ItemType Directory -Path $AppSmokeLogs, $AppSmokeData, $AppSmokeWv2 -Force | Out-Null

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
            $ErrLogPath = Join-Path $AppSmokeLogs "startup_error.log"
            $PanicLogPath = Join-Path $AppSmokeLogs "rust_panic.log"
            $TraceLogPath = Join-Path $AppSmokeLogs "boot_trace.log"
            $ErrLog = if (Test-Path -LiteralPath $ErrLogPath) { Get-Content -LiteralPath $ErrLogPath -Raw } else { "<none>" }
            $PanicLog = if (Test-Path -LiteralPath $PanicLogPath) { Get-Content -LiteralPath $PanicLogPath -Raw } else { "<none>" }
            $TraceLog = if (Test-Path -LiteralPath $TraceLogPath) { Get-Content -LiteralPath $TraceLogPath -Raw } else { "<none>" }
            $ExpectedPrefix = Get-NormalizedDirPrefix -RootDir $StageDir
            $LivePy = @(Get-Process -Name "python" -ErrorAction SilentlyContinue | ForEach-Object { "$($_.Id):$($_.Path)" }) -join '; '
            $LogList = @(Get-ChildItem -LiteralPath $AppSmokeLogs -Force -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name) -join ', '
            throw "Staged FUSE.exe (PID=$($AppProc.Id), HasExited=$($AppProc.HasExited)) did not spawn child python.exe sidecar under Job Object within 20s. expected_prefix=$ExpectedPrefix live_python=[$LivePy] logs=[$LogList] boot_trace=$TraceLog startup_error.log=$ErrLog rust_panic.log=$PanicLog"
        }
        if (Test-Path (Join-Path $AppSmokeLogs "rust_panic.log")) {
            throw "Staged FUSE.exe recorded a panic in rust_panic.log during startup"
        }
        Write-Host "Staged FUSE.exe (PID=$($AppProc.Id)) spawned sidecar python.exe (PID=$($ChildPyProcs[0].Id)) under Win32 Job Object."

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
        Stop-StagedProcesses -RootDir $StageDir -Names @("python")
        Stop-ScopedWebView2Processes -Wv2DataDir $AppSmokeWv2
        Remove-Item -Recurse -Force $AppSmokeDir -ErrorAction SilentlyContinue
    }
}

function Invoke-WebDriverSmokeTest([string]$StagedExe, [string]$StageDir, [string]$EmbedPy) {
    $TauriDriverCmd = Get-Command tauri-driver -ErrorAction SilentlyContinue
    $EdgeDriverCmd = Get-Command msedgedriver -ErrorAction SilentlyContinue
    if (-not $TauriDriverCmd -or -not $EdgeDriverCmd) {
        $MissingDrivers = @(
            if (-not $TauriDriverCmd) { "tauri-driver" }
            if (-not $EdgeDriverCmd) { "msedgedriver" }
        ) -join ", "
        throw "-RunTauriDriver requested, but missing on PATH: $MissingDrivers"
    }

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
    $DriverPsi.EnvironmentVariables["FUSE_NONINTERACTIVE"] = "1"
    $DriverPsi.EnvironmentVariables["FUSE_DIAGNOSTICS_EXPORT_DIR"] = $WdSmokeDir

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
        $CspScript = @{ script = $CspJs; args = @() } | ConvertTo-Json -Compress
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
        Invoke-NativeAllowStderr { $DiagVerifyPy | & $EmbedPy - $WdBundleZip $InitialToken $WdCanaryUser }
        if ($LASTEXITCODE -ne 0) {
            throw "WebDriver diagnostics bundle PII verification failed on $WdBundleZip"
        }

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
        Stop-StagedProcesses -RootDir $StageDir -Names @("FUSE")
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
        Stop-StagedProcesses -RootDir $StageDir -Names @("FUSE", "python")
        Stop-ScopedWebView2Processes -Wv2DataDir $WdWv2
        Remove-Item -Recurse -Force $WdSmokeDir -ErrorAction SilentlyContinue
    }
}

function New-DeterministicPortableZip([string]$StageDir, [string]$ZipPath, [string]$ProjectRoot, [string]$ZipBuilderPy) {
    if (Test-Path -LiteralPath $ZipPath) { Remove-Item -Force -LiteralPath $ZipPath }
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
    Invoke-NativeAllowStderr { $ZipScript | & $ZipBuilderPy - $StageDir $ZipPath $ProjectRoot }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $ZipPath -PathType Leaf)) {
        throw "Deterministic zipfile archive creation failed"
    }
    if ((Get-Item -LiteralPath $ZipPath).Length -gt 250MB) {
        throw "NFR-D3 violation: $ZipPath exceeds 250 MB ceiling ($((Get-Item -LiteralPath $ZipPath).Length) bytes)"
    }
    $ZipSha256 = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash.ToLower()
    $ZipFileName = [System.IO.Path]::GetFileName($ZipPath)
    [System.IO.File]::WriteAllText("$ZipPath.sha256", "$ZipSha256  $ZipFileName`n", (New-Object System.Text.UTF8Encoding($false)))
}
