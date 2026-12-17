<#
.SYNOPSIS
    Runs the dedicated real-Tauri WebView2 E2E suite (apps/desktop/e2e-tauri/) against a compiled FUSE.exe.
.DESCRIPTION
    Resolves tauri-driver and msedgedriver, launches tauri-driver against an isolated temp profile,
    executes apps/desktop/e2e-tauri/runner.ts on Node 24+, and guarantees zero orphan python.exe /
    FUSE.exe / tauri-driver.exe processes and clean temp directory teardown.
#>
[CmdletBinding()]
param(
    [string]$ExePath = "",
    [string]$StageDir = "",
    [int]$DriverPort = 4444,
    [switch]$RequireDriver,
    [switch]$DeElevated
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

$IsAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if ($IsAdmin -and -not $DeElevated) {
    $GsudoCmd = Get-Command gsudo -ErrorAction SilentlyContinue
    $GsudoCandidates = @(
        $(if ($GsudoCmd -and $GsudoCmd.Source) { $GsudoCmd.Source }),
        "C:\Program Files\gsudo\Current\gsudo.exe",
        "C:\tools\gsudo\Current\gsudo.exe",
        "C:\ProgramData\chocolatey\bin\gsudo.exe",
        "C:\ProgramData\chocolatey\lib\gsudo\bin\gsudo.exe"
    )
    $GsudoPath = $GsudoCandidates |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) -and (Test-Path -LiteralPath $_ -PathType Leaf) } |
        Select-Object -First 1
    if ($GsudoPath) {
        Write-Host "Re-launching run_e2e_tauri.ps1 at Medium integrity via gsudo ($GsudoPath)..."
        $PwshExe = (Get-Process -Id $PID).Path
        $ChildArgs = @("-NoLogo", "-NoProfile", "-File", $PSCommandPath, "-DriverPort", "$DriverPort", "-DeElevated")
        if (-not [string]::IsNullOrWhiteSpace($ExePath)) { $ChildArgs += @("-ExePath", $ExePath) }
        if (-not [string]::IsNullOrWhiteSpace($StageDir)) { $ChildArgs += @("-StageDir", $StageDir) }
        if ($RequireDriver) { $ChildArgs += "-RequireDriver" }
        & $GsudoPath --direct --integrity Medium $PwshExe @ChildArgs
        if ($LASTEXITCODE -ne 0) {
            throw "De-elevated run_e2e_tauri.ps1 exited with code $LASTEXITCODE"
        }
        return
    }
    $Msg = "Running elevated without gsudo; WebView2 Runtime 150+ ignores WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS when elevated, so tauri-driver /session will time out."
    if ($RequireDriver) {
        throw $Msg
    }
    Write-Warning $Msg
}

function Resolve-BinaryPath([string]$ExeName, [string[]]$ExtraDirs) {
    $cmd = Get-Command $ExeName -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -and (Test-Path -LiteralPath $cmd.Source -PathType Leaf)) {
        return $cmd.Source
    }
    foreach ($candidate in $ExtraDirs) {
        if ([string]::IsNullOrWhiteSpace($candidate)) { continue }
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
        $joined = Join-Path $candidate $ExeName
        if (Test-Path -LiteralPath $joined -PathType Leaf) {
            return (Resolve-Path -LiteralPath $joined).Path
        }
    }
    return $null
}

function Get-FreeLoopbackPort {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
    $listener.Start()
    try {
        return ([System.Net.IPEndPoint]$listener.LocalEndpoint).Port
    } finally {
        $listener.Stop()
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

function Get-NormalizedPrefix([string]$RootDir) {
    return (Resolve-LongPath -Path $RootDir).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
}

function Get-StagedProcesses([string]$RootDir, [string[]]$Names) {
    $prefix = Get-NormalizedPrefix -RootDir $RootDir
    return @(
        Get-Process -Name $Names -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -and (Resolve-LongPath -Path $_.Path).StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase) }
    )
}

function Stop-ScopedWebView2Processes([string]$Wv2Dir) {
    if ([string]::IsNullOrWhiteSpace($Wv2Dir)) { return }
    $longDir = Resolve-LongPath -Path $Wv2Dir
    Get-CimInstance Win32_Process -Filter "Name = 'msedgewebview2.exe'" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.CommandLine -and (
                $_.CommandLine.IndexOf($Wv2Dir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0 -or
                $_.CommandLine.IndexOf($longDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0
            )
        } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

$TauriDriverPath = Resolve-BinaryPath -ExeName "tauri-driver.exe" -ExtraDirs @(
    (Join-Path $env:USERPROFILE ".cargo\bin"),
    (Join-Path $env:USERPROFILE ".local\bin")
)
$EdgeDriverPath = Resolve-BinaryPath -ExeName "msedgedriver.exe" -ExtraDirs @(
    $env:EDGEWEBDRIVER,
    "C:\SeleniumWebDrivers\EdgeDriver",
    (Join-Path $env:USERPROFILE ".cargo\bin"),
    (Join-Path $env:USERPROFILE ".local\bin")
)

$MissingDrivers = @()
if (-not $TauriDriverPath) { $MissingDrivers += "tauri-driver.exe" }
if (-not $EdgeDriverPath) { $MissingDrivers += "msedgedriver.exe" }

if ($MissingDrivers.Count -gt 0) {
    $MissingList = $MissingDrivers -join ", "
    $DiagMsg = "Real-Tauri WebView2 E2E prerequisites missing: $MissingList. " +
        "Install tauri-driver ('cargo install tauri-driver') and place matching msedgedriver.exe on PATH, " +
        "EDGEWEBDRIVER, or C:\SeleniumWebDrivers\EdgeDriver."
    if ($RequireDriver) {
        throw $DiagMsg
    }
    Write-Host "[SKIP] $DiagMsg"
    exit 0
}

if ([string]::IsNullOrWhiteSpace($ExePath)) {
    if (-not [string]::IsNullOrWhiteSpace($StageDir)) {
        $ExePath = Join-Path $StageDir "FUSE.exe"
    } else {
        $ExePath = Join-Path $RepoRoot "dist\FUSE\FUSE.exe"
    }
}
if (-not (Test-Path -LiteralPath $ExePath -PathType Leaf)) {
    throw "Compiled FUSE.exe not found at '$ExePath'. Pass -ExePath <path-to-FUSE.exe> or stage dist\FUSE\FUSE.exe first."
}
$ResolvedExe = (Resolve-Path -LiteralPath $ExePath).Path
$ResolvedStageDir = if (-not [string]::IsNullOrWhiteSpace($StageDir)) {
    (Resolve-Path -LiteralPath $StageDir).Path
} else {
    Split-Path -Parent $ResolvedExe
}
$ResourcesDir = Join-Path $ResolvedStageDir "resources"

$NodeCmd = Get-Command node -ErrorAction SilentlyContinue
if (-not $NodeCmd) {
    throw "Node.js (v22.6+ / v24+) is required on PATH to execute apps/desktop/e2e-tauri/runner.ts"
}

$RunnerScript = Join-Path $RepoRoot "apps\desktop\e2e-tauri\runner.ts"
if (-not (Test-Path -LiteralPath $RunnerScript -PathType Leaf)) {
    throw "E2E runner script not found at '$RunnerScript'"
}

$TempRoot = Join-Path (Resolve-LongPath -Path $env:TEMP) ("fuse-e2e-tauri-" + [Guid]::NewGuid().ToString("N"))
$DataDir = Join-Path $TempRoot "data"
$LogDir = Join-Path $TempRoot "logs"
$Wv2Dir = Join-Path $TempRoot "webview2"
New-Item -ItemType Directory -Path $DataDir, $LogDir, $Wv2Dir -Force | Out-Null

$NativePort = Get-FreeLoopbackPort
$DriverUrl = "http://127.0.0.1:$DriverPort"

Write-Host "Starting tauri-driver ($TauriDriverPath) on port $DriverPort (native-port=$NativePort, driver=$EdgeDriverPath)"
Write-Host "Target binary: $ResolvedExe (StageDir=$ResolvedStageDir)"

$DriverPsi = New-Object System.Diagnostics.ProcessStartInfo
$DriverPsi.FileName = $TauriDriverPath
$DriverPsi.Arguments = "--port $DriverPort --native-port $NativePort --native-driver `"$EdgeDriverPath`""
$DriverPsi.WorkingDirectory = $ResolvedStageDir
$DriverPsi.UseShellExecute = $false
$DriverPsi.CreateNoWindow = $true
$DriverPsi.EnvironmentVariables["FUSE_LOG_DIR"] = $LogDir
$DriverPsi.EnvironmentVariables["FUSED_DATA_DIR"] = $DataDir
$DriverPsi.EnvironmentVariables["WEBVIEW2_USER_DATA_FOLDER"] = $Wv2Dir
$DriverPsi.EnvironmentVariables["FUSE_RESOURCES_DIR"] = $ResourcesDir
$DriverPsi.EnvironmentVariables["FUSE_NONINTERACTIVE"] = "1"
$DriverPsi.EnvironmentVariables["CI"] = "1"

$DriverProc = $null
$DriverPid = $null
$RunnerExit = 1
$OrphanFailure = $null
$FailureLogDump = ""

try {
    $DriverProc = [System.Diagnostics.Process]::Start($DriverPsi)
    $DriverPid = $DriverProc.Id

    $StatusSw = [System.Diagnostics.Stopwatch]::StartNew()
    $DriverReady = $false
    while ($StatusSw.ElapsedMilliseconds -lt 15000) {
        if ($DriverProc.HasExited) {
            throw "tauri-driver exited prematurely with code $($DriverProc.ExitCode)"
        }
        try {
            $st = Invoke-RestMethod -Method Get -Uri "$DriverUrl/status" -TimeoutSec 2
            if ($st.value.ready -eq $true) {
                $DriverReady = $true
                break
            }
        } catch {}
        [void]$DriverProc.WaitForExit(100)
    }
    if (-not $DriverReady) {
        throw "tauri-driver /status at $DriverUrl did not become ready within 15s"
    }

    $PrevEnv = @{
        TAURI_DRIVER_URL         = $env:TAURI_DRIVER_URL
        FUSE_E2E_EXE_PATH        = $env:FUSE_E2E_EXE_PATH
        FUSE_E2E_STAGE_DIR       = $env:FUSE_E2E_STAGE_DIR
        FUSED_DATA_DIR           = $env:FUSED_DATA_DIR
        FUSE_LOG_DIR             = $env:FUSE_LOG_DIR
        WEBVIEW2_USER_DATA_FOLDER = $env:WEBVIEW2_USER_DATA_FOLDER
        FUSE_RESOURCES_DIR       = $env:FUSE_RESOURCES_DIR
        FUSE_NONINTERACTIVE      = $env:FUSE_NONINTERACTIVE
        CI                       = $env:CI
    }
    try {
        $env:TAURI_DRIVER_URL = $DriverUrl
        $env:FUSE_E2E_EXE_PATH = $ResolvedExe
        $env:FUSE_E2E_STAGE_DIR = $ResolvedStageDir
        $env:FUSED_DATA_DIR = $DataDir
        $env:FUSE_LOG_DIR = $LogDir
        $env:WEBVIEW2_USER_DATA_FOLDER = $Wv2Dir
        $env:FUSE_RESOURCES_DIR = $ResourcesDir
        $env:FUSE_NONINTERACTIVE = "1"
        $env:CI = "1"

        $PrevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $NodeCmd.Source $RunnerScript
            $RunnerExit = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $PrevPref
        }
    } finally {
        foreach ($kv in $PrevEnv.GetEnumerator()) {
            if ($null -eq $kv.Value) {
                Remove-Item -Path ("Env:" + $kv.Key) -ErrorAction SilentlyContinue
            } else {
                Set-Item -Path ("Env:" + $kv.Key) -Value $kv.Value
            }
        }
    }
} finally {
    if ($DriverProc) {
        if (-not $DriverProc.HasExited) {
            try { $DriverProc.Kill() } catch {}
            try { [void]$DriverProc.WaitForExit(3000) } catch {}
        }
        $DriverProc.Dispose()
    }

    $ReapSw = [System.Diagnostics.Stopwatch]::StartNew()
    $SurvivingStaged = @(Get-StagedProcesses -RootDir $ResolvedStageDir -Names @("python", "FUSE"))
    while ($SurvivingStaged.Count -gt 0 -and $ReapSw.ElapsedMilliseconds -lt 2500) {
        Start-Sleep -Milliseconds 100
        $SurvivingStaged = @(Get-StagedProcesses -RootDir $ResolvedStageDir -Names @("python", "FUSE"))
    }
    $SurvivingDriver = if ($DriverPid) { Get-Process -Id $DriverPid -ErrorAction SilentlyContinue } else { $null }

    if ($SurvivingStaged.Count -gt 0) {
        $Desc = ($SurvivingStaged | ForEach-Object { "$($_.ProcessName)($($_.Id))" }) -join ", "
        $OrphanFailure = "Orphan staged processes survived after E2E teardown: $Desc"
        $SurvivingStaged | Stop-Process -Force -ErrorAction SilentlyContinue
    }
    if ($SurvivingDriver) {
        $OrphanFailure = if ($OrphanFailure) { "$OrphanFailure; tauri-driver($DriverPid) survived" } else { "tauri-driver($DriverPid) survived after teardown" }
        Stop-Process -Id $DriverPid -Force -ErrorAction SilentlyContinue
    }

    Stop-ScopedWebView2Processes -Wv2Dir $Wv2Dir
    if ($RunnerExit -ne 0) {
        $TracePath = Join-Path $LogDir "boot_trace.log"
        $ErrLogPath = Join-Path $LogDir "startup_error.log"
        $PanicLogPath = Join-Path $LogDir "rust_panic.log"
        $TraceText = if (Test-Path -LiteralPath $TracePath) { (Get-Content -LiteralPath $TracePath -Raw).Trim() } else { "<none>" }
        $ErrText = if (Test-Path -LiteralPath $ErrLogPath) { (Get-Content -LiteralPath $ErrLogPath -Raw).Trim() } else { "<none>" }
        $PanicText = if (Test-Path -LiteralPath $PanicLogPath) { (Get-Content -LiteralPath $PanicLogPath -Raw).Trim() } else { "<none>" }
        $LogFiles = @(Get-ChildItem -LiteralPath $LogDir -Force -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name) -join ", "
        $FailureLogDump = " logs=[$LogFiles] boot_trace=$TraceText startup_error.log=$ErrText rust_panic.log=$PanicText"
    }
    Remove-Item -Recurse -Force -LiteralPath $TempRoot -ErrorAction SilentlyContinue
}

if ($RunnerExit -ne 0) {
    throw "Real-Tauri WebView2 E2E runner exited with code $RunnerExit.$FailureLogDump"
}
if ($OrphanFailure) {
    throw $OrphanFailure
}
Write-Host "Real-Tauri WebView2 E2E completed cleanly with 0 orphan processes."
exit 0
