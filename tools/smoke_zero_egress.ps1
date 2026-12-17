<#
.SYNOPSIS
    Automated zero-egress verification (NFR-S1) for FUSE offline desktop and sidecar workflows.
.DESCRIPTION
    Exercises the full end-to-end offline workflow (ingest -> profile -> normalize -> metablocking ->
    train -> predict -> cluster -> SLT review -> incremental -> survivorship export -> SQL Console ->
    Vega charts) scoped to FUSE.exe, staged python.exe, and msedgewebview2.exe.

    When run elevated, installs temporary outbound non-loopback Windows Firewall block rules and an
    ETW Microsoft-Windows-TCPIP trace session, asserting 0 non-loopback TCP/UDP packets.
    Supports -DryRun and non-admin socket-table fallback unless -RequireFirewallAudit is set.
#>
[CmdletBinding()]
param(
    [string]$StageDir = "dist\FUSE",
    [switch]$UseEngineVenv = $false,
    [switch]$DryRun = $false,
    [switch]$RequireFirewallAudit = $false,
    [int]$TimeoutSec = 120
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false
$script:IsWin = if (Test-Path Variable:IsWindows) { [bool]$IsWindows } else { $true }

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

function Test-IsAdministrator {
    if (-not $script:IsWin) { return $false }
    $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object System.Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-AddressHostPart([string]$RawEndpoint) {
    if ([string]::IsNullOrWhiteSpace($RawEndpoint)) { return "" }
    $trimmed = $RawEndpoint.Trim()
    if ($trimmed -match '^\[([^\]]+)\](?::\d+)?$') {
        return $Matches[1]
    }
    if ($trimmed -match '^(\d{1,3}(?:\.\d{1,3}){3}):\d+$') {
        return $Matches[1]
    }
    return $trimmed
}

function Test-IsLoopbackOrUnspecifiedAddress([string]$Address) {
    $clean = Get-AddressHostPart -RawEndpoint $Address
    if ([string]::IsNullOrWhiteSpace($clean)) { return $true }
    if ($clean -in @("0.0.0.0", "::", "*", "127.0.0.1", "::1", "localhost")) {
        return $true
    }
    $parsed = $null
    if ([System.Net.IPAddress]::TryParse($clean, [ref]$parsed)) {
        if ($parsed.IsIPv4MappedToIPv6) { $parsed = $parsed.MapToIPv4() }
        if ([System.Net.IPAddress]::IsLoopback($parsed)) { return $true }
        if ($parsed.Equals([System.Net.IPAddress]::Any) -or $parsed.Equals([System.Net.IPAddress]::IPv6Any)) {
            return $true
        }
    }
    return $false
}

# ETW Microsoft-Windows-TCPIP reports addresses as raw SOCKADDR hex blobs (AF_INET=0200..., AF_INET6=1700...).
function ConvertFrom-EtwSockAddr([string]$Value) {
    if ($Value -notmatch '^(?:[0-9A-Fa-f]{2})+$' -or $Value.Length -lt 16) { return $Value }
    $bytes = [byte[]]::new($Value.Length / 2)
    for ($i = 0; $i -lt $bytes.Length; $i++) { $bytes[$i] = [Convert]::ToByte($Value.Substring(2 * $i, 2), 16) }
    $family = $bytes[0] + 256 * $bytes[1]
    if ($family -eq 2 -and $bytes.Length -ge 8) {
        return ([System.Net.IPAddress]::new([byte[]]$bytes[4..7])).ToString()
    }
    if ($family -eq 23 -and $bytes.Length -ge 24) {
        return ([System.Net.IPAddress]::new([byte[]]$bytes[8..23])).ToString()
    }
    return $Value
}

function Get-EtwSockAddrPort([string]$Value) {
    if ($Value -notmatch '^(?:[0-9A-Fa-f]{2})+$' -or $Value.Length -lt 8) { return "" }
    return [string][Convert]::ToInt32($Value.Substring(4, 4), 16)
}

# pid -> "image | command line" captured while tracked processes are alive, for violation diagnostics.
$script:PidInfo = @{}
function Register-PidInfo([int]$ProcessId) {
    if ($script:PidInfo.ContainsKey($ProcessId)) { return }
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction SilentlyContinue
    if ($proc) {
        $cmd = [string]$proc.CommandLine
        if ($cmd.Length -gt 2000) { $cmd = $cmd.Substring(0, 2000) + "..." }
        $script:PidInfo[$ProcessId] = "$($proc.Name) | $cmd"
    }
}
function Format-PidInfo([int]$ProcessId) {
    if ($script:PidInfo.ContainsKey($ProcessId)) { return " proc=[$($script:PidInfo[$ProcessId])]" }
    return ""
}

function Assert-ZeroEgressAuditLogs {
    param(
        [Parameter(Mandatory = $true)][datetime]$AuditStartUtc,
        [Parameter(Mandatory = $true)][string[]]$TargetBinaries,
        [Parameter(Mandatory = $true)][int[]]$TrackedPids,
        [string]$EtwEtlPath = "",
        [switch]$RequireEtwFile = $false
    )
    $pidSet = New-Object System.Collections.Generic.HashSet[int]
    foreach ($p in $TrackedPids) {
        if ($p -gt 0) { [void]$pidSet.Add($p) }
    }
    $ntSuffixes = @($TargetBinaries | ForEach-Object { $_ -replace '^[A-Za-z]:', '' } | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    $violations = New-Object System.Collections.Generic.List[string]
    $headerOnly = New-Object System.Collections.Generic.List[string]

    # 1. Inspect WFP / Windows Firewall Security events (5152/5157) using PID + NT device-path suffix matching.
    $secEvents = @(
        Get-WinEvent -FilterHashtable @{
            LogName   = "Security"
            Id        = @(5152, 5157)
            StartTime = $AuditStartUtc
        } -ErrorAction SilentlyContinue
    )
    foreach ($ev in $secEvents) {
        $xml = $null
        try { $xml = [xml]$ev.ToXml() } catch { continue }
        $dataMap = @{}
        foreach ($node in @($xml.SelectNodes("/*[local-name()='Event']/*[local-name()='EventData']/*[local-name()='Data']"))) {
            if ($null -eq $node) { continue }
            $attrName = $node.GetAttribute("Name")
            if ($attrName) { $dataMap[$attrName] = [string]$node.InnerText }
        }
        $evPid = 0
        $pidMatched = ($dataMap.ContainsKey("ProcessId") -and [int]::TryParse($dataMap["ProcessId"], [ref]$evPid) -and $pidSet.Contains($evPid))
        $appName = if ($dataMap.ContainsKey("Application")) { $dataMap["Application"] } else { "" }
        $pathMatched = $false
        if (-not [string]::IsNullOrWhiteSpace($appName)) {
            foreach ($suffix in $ntSuffixes) {
                if ($appName.EndsWith($suffix, [System.StringComparison]::OrdinalIgnoreCase) -or
                    $appName.IndexOf($suffix, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
                    $pathMatched = $true
                    break
                }
            }
        }
        if ($pidMatched -or $pathMatched) {
            $dest = if ($dataMap.ContainsKey("DestAddress")) { $dataMap["DestAddress"] } else { "" }
            $destPort = if ($dataMap.ContainsKey("DestPort")) { $dataMap["DestPort"] } else { "" }
            if ([string]::IsNullOrWhiteSpace($dest) -or -not (Test-IsLoopbackOrUnspecifiedAddress -Address $dest)) {
                $violations.Add("Security/$($ev.Id) pid=$evPid app=$appName dest=$dest port=$destPort proto=$($dataMap['Protocol'])$(Format-PidInfo -ProcessId $evPid)")
            }
        }
    }

    # 2. Inspect stopped ETW Microsoft-Windows-TCPIP trace file (.etl) for non-loopback remote endpoints.
    if ($RequireEtwFile -and (-not (Test-Path -LiteralPath $EtwEtlPath -PathType Leaf))) {
        throw "NFR-S1 zero-egress audit FAILED: expected ETW Microsoft-Windows-TCPIP trace file missing at '$EtwEtlPath'."
    }
    if (-not [string]::IsNullOrWhiteSpace($EtwEtlPath) -and (Test-Path -LiteralPath $EtwEtlPath -PathType Leaf)) {
        $etwEvents = @()
        try {
            $etwEvents = @(Get-WinEvent -Path $EtwEtlPath -Oldest -ErrorAction Stop)
        } catch {
            if ($_.Exception.Message -notmatch 'No events were found') {
                if ($RequireEtwFile) {
                    throw "NFR-S1 zero-egress audit FAILED: unable to read ETW trace '$EtwEtlPath': $($_.Exception.Message)"
                }
            }
        }
        foreach ($ev in $etwEvents) {
            $xml = $null
            try { $xml = [xml]$ev.ToXml() } catch { continue }
            $dataNodes = @($xml.SelectNodes("/*[local-name()='Event']/*[local-name()='EventData']/*[local-name()='Data']"))
            # The ETW header PID is whatever process was on-CPU when tcpip.sys logged the event (often a DPC),
            # so only a payload PID attributes traffic. Header-only matches are reported, not failed.
            $payloadPid = $null
            foreach ($node in $dataNodes) {
                if ($null -eq $node) { continue }
                $dPid = 0
                if ($node.GetAttribute("Name") -match '(?i)^p(rocess)?id$' -and [int]::TryParse([string]$node.InnerText, [ref]$dPid)) {
                    $payloadPid = $dPid
                    break
                }
            }
            $headerPid = if ($null -ne $ev.ProcessId) { [int]$ev.ProcessId } else { 0 }
            $sink = $null
            if ($null -ne $payloadPid) {
                if ($pidSet.Contains($payloadPid)) { $sink = $violations }
            } elseif ($pidSet.Contains($headerPid)) {
                $sink = $headerOnly
            }
            if ($null -eq $sink) { continue }
            $evPid = if ($null -ne $payloadPid) { $payloadPid } else { $headerPid }
            foreach ($node in $dataNodes) {
                if ($null -eq $node) { continue }
                $name = $node.GetAttribute("Name")
                $val = [string]$node.InnerText
                if ([string]::IsNullOrWhiteSpace($val)) { continue }
                if ($name -match '(?i)^((remote|dst|dest|peer).*addr(ess)?|ipaddress)$') {
                    $decoded = ConvertFrom-EtwSockAddr -Value $val
                    if (-not (Test-IsLoopbackOrUnspecifiedAddress -Address $decoded)) {
                        $port = Get-EtwSockAddrPort -Value $val
                        $portText = if ($port) { " port=$port" } else { "" }
                        $procText = if ([object]::ReferenceEquals($sink, $violations)) { Format-PidInfo -ProcessId $evPid } else { "" }
                        $sink.Add("ETW-TCPIP id=$($ev.Id) pid=$evPid $name=$decoded$portText$procText")
                    }
                }
            }
        }
    }

    if ($headerOnly.Count -gt 0) {
        $hoUnique = @($headerOnly | Select-Object -Unique | Select-Object -First 20)
        Write-Warning ("ETW header-PID-only non-loopback events (unattributable, not failing; $($headerOnly.Count) total): " + ($hoUnique -join "; "))
    }

    if ($violations.Count -gt 0) {
        $unique = @($violations | Select-Object -Unique)
        $shown = @($unique | Select-Object -First 20)
        throw ("NFR-S1 zero-egress audit FAILED ($($violations.Count) non-loopback violation(s), $($unique.Count) unique; first $($shown.Count)): " + ($shown -join "; "))
    }
}

function Find-WebView2Binaries([string]$StagedRoot) {
    $candidates = New-Object System.Collections.Generic.List[string]
    $roots = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($StagedRoot)) {
        $roots.Add((Join-Path $StagedRoot "WebView2"))
    }
    foreach ($envName in @("FUSE_WEBVIEW2_DIR", "ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")) {
        $val = [Environment]::GetEnvironmentVariable($envName)
        if ([string]::IsNullOrWhiteSpace($val)) { continue }
        if ($envName -eq "FUSE_WEBVIEW2_DIR") {
            $roots.Add($val)
        } else {
            $roots.Add((Join-Path $val "Microsoft\EdgeWebView\Application"))
        }
    }
    foreach ($root in $roots) {
        if (-not (Test-Path -LiteralPath $root -PathType Container)) { continue }
        foreach ($exe in (Get-ChildItem -LiteralPath $root -Filter "msedgewebview2.exe" -Recurse -File -ErrorAction SilentlyContinue)) {
            if (-not $candidates.Contains($exe.FullName)) {
                $candidates.Add($exe.FullName)
            }
        }
    }
    return $candidates.ToArray()
}

function Get-ScopedTrackedPids([int[]]$ExplicitPids, [string]$Wv2DataDir) {
    $pidSet = New-Object System.Collections.Generic.HashSet[int]
    foreach ($p in $ExplicitPids) {
        if ($p -gt 0) { [void]$pidSet.Add($p) }
    }
    if (-not [string]::IsNullOrWhiteSpace($Wv2DataDir)) {
        foreach ($proc in (Get-CimInstance Win32_Process -Filter "Name = 'msedgewebview2.exe'" -ErrorAction SilentlyContinue)) {
            if ($proc.CommandLine -and $proc.CommandLine.IndexOf($Wv2DataDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
                [void]$pidSet.Add([int]$proc.ProcessId)
            }
        }
    }
    foreach ($p in $pidSet) { Register-PidInfo -ProcessId $p }
    return @($pidSet)
}

function Assert-ZeroNonLoopbackSockets([int[]]$TrackedPids, [string]$StageLabel) {
    if ($TrackedPids.Count -eq 0) { return }
    $violations = New-Object System.Collections.Generic.List[string]
    if (Get-Command "Get-NetTCPConnection" -ErrorAction SilentlyContinue) {
        $tcp = @(Get-NetTCPConnection -OwningProcess $TrackedPids -ErrorAction SilentlyContinue)
        foreach ($conn in $tcp) {
            if (-not (Test-IsLoopbackOrUnspecifiedAddress -Address $conn.RemoteAddress)) {
                $violations.Add("TCP pid=$($conn.OwningProcess) $($conn.LocalAddress):$($conn.LocalPort) -> $($conn.RemoteAddress):$($conn.RemotePort) ($($conn.State))")
            }
        }
    }
    if (Get-Command "Get-NetUDPEndpoint" -ErrorAction SilentlyContinue) {
        $udp = @(Get-NetUDPEndpoint -OwningProcess $TrackedPids -ErrorAction SilentlyContinue)
        foreach ($ep in $udp) {
            if (-not (Test-IsLoopbackOrUnspecifiedAddress -Address $ep.LocalAddress)) {
                $violations.Add("UDP pid=$($ep.OwningProcess) bound to non-loopback $($ep.LocalAddress):$($ep.LocalPort)")
            }
        }
    }
    if ($violations.Count -gt 0) {
        throw ("NFR-S1 zero-egress violation during ${StageLabel}: " + ($violations -join "; "))
    }
}

function Invoke-FuseApi {
    param(
        [Parameter(Mandatory = $true)][string]$Method,
        [Parameter(Mandatory = $true)][string]$Uri,
        [Parameter(Mandatory = $true)][hashtable]$Headers,
        [object]$Body = $null,
        [int]$RequestTimeoutSec = 30
    )
    $params = @{
        Method     = $Method
        Uri        = $Uri
        Headers    = $Headers
        TimeoutSec = $RequestTimeoutSec
    }
    if ($null -ne $Body) {
        $params["ContentType"] = "application/json"
        $params["Body"] = ($Body | ConvertTo-Json -Depth 10 -Compress)
    }
    return Invoke-RestMethod @params
}

function Wait-FuseJob {
    param(
        [Parameter(Mandatory = $true)][string]$BaseUrl,
        [Parameter(Mandatory = $true)][string]$JobId,
        [Parameter(Mandatory = $true)][hashtable]$Headers,
        [int[]]$TrackedPids = @(),
        [string]$StageLabel = "job",
        [int]$MaxWaitSec = 90
    )
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt $MaxWaitSec) {
        Assert-ZeroNonLoopbackSockets -TrackedPids $TrackedPids -StageLabel $StageLabel
        $job = Invoke-FuseApi -Method "Get" -Uri "$BaseUrl/jobs/$JobId" -Headers $Headers
        $status = [string]$job.status
        if ($status -in @("done", "completed", "succeeded")) {
            return $job
        }
        if ($status -in @("failed", "cancelled", "error")) {
            throw "FUSE job '$JobId' ($StageLabel) terminated with status '$status': $($job | ConvertTo-Json -Compress)"
        }
        Start-Sleep -Milliseconds 150
    }
    throw "Timed out after ${MaxWaitSec}s waiting for FUSE job '$JobId' ($StageLabel)."
}

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ResolvedStageDir = if ([System.IO.Path]::IsPathRooted($StageDir)) {
    [System.IO.Path]::GetFullPath($StageDir)
} else {
    [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot $StageDir))
}

$HasStagedBundle = (
    (-not $UseEngineVenv) -and
    (Test-Path -LiteralPath (Join-Path $ResolvedStageDir "FUSE.exe") -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $ResolvedStageDir "python\python.exe") -PathType Leaf)
)

$TargetBinaries = New-Object System.Collections.Generic.List[string]
if ($HasStagedBundle) {
    $PythonExe = Join-Path $ResolvedStageDir "python\python.exe"
    $FuseExe = Join-Path $ResolvedStageDir "FUSE.exe"
    $ResourcesDir = Join-Path $ResolvedStageDir "resources"
    $WorkDir = $ResolvedStageDir
    $TargetBinaries.Add($FuseExe)
    $TargetBinaries.Add($PythonExe)
} else {
    $VenvPy = if ($script:IsWin) {
        Join-Path $ProjectRoot "engine\.venv\Scripts\python.exe"
    } else {
        Join-Path $ProjectRoot "engine/.venv/bin/python"
    }
    if (-not (Test-Path -LiteralPath $VenvPy -PathType Leaf)) {
        throw "Neither staged bundle '$ResolvedStageDir' nor engine venv '$VenvPy' was found."
    }
    $PythonExe = $VenvPy
    $FuseExe = $null
    $ResourcesDir = Join-Path $ProjectRoot "resources"
    $WorkDir = Join-Path $ProjectRoot "engine"
    $TargetBinaries.Add($PythonExe)
}

foreach ($wv2Bin in (Find-WebView2Binaries -StagedRoot $(if ($HasStagedBundle) { $ResolvedStageDir } else { "" }))) {
    $TargetBinaries.Add($wv2Bin)
}

$IsAdmin = Test-IsAdministrator
if ($RequireFirewallAudit -and -not $IsAdmin) {
    throw "-RequireFirewallAudit requires an elevated Administrator PowerShell session to manage Windows Firewall and ETW Microsoft-Windows-TCPIP."
}

$RunId = [Guid]::NewGuid().ToString("N").Substring(0, 12)
$RuleGroup = "FUSE-ZeroEgress-$RunId"
$EtwSession = "FUSEZeroEgress_$RunId"
$TmpRoot = if ($env:TEMP) { $env:TEMP } else { [System.IO.Path]::GetTempPath() }
$RunRoot = Join-Path $TmpRoot "fuse-zero-egress-$RunId"
$EtwEtlPath = Join-Path $RunRoot "tcpip.etl"
$LogmanPath = if ($script:IsWin) { Join-Path ([Environment]::SystemDirectory) "logman.exe" } else { "logman.exe" }

if ($DryRun) {
    Write-Host "[DRY-RUN] Zero-egress smoke configuration valid."
    Write-Host "  Mode: $(if ($HasStagedBundle) { 'staged-portable' } else { 'engine-venv' })"
    Write-Host "  Elevated (Firewall + ETW Microsoft-Windows-TCPIP): $IsAdmin"
    Write-Host "  Scoped binaries ($($TargetBinaries.Count)): $($TargetBinaries -join ', ')"
    exit 0
}
if (-not $script:IsWin) {
    throw "Live zero-egress smoke requires Windows."
}

$LogsDir = Join-Path $RunRoot "logs"
$DataDir = Join-Path $RunRoot "data"
$Wv2Dir = Join-Path $RunRoot "webview2"
$ProjectDir = Join-Path $RunRoot "project.fuse"
$ExportDir = Join-Path $RunRoot "exports"
$IncrCsvPath = Join-Path $RunRoot "incremental_batch.csv"
New-Item -ItemType Directory -Path $LogsDir, $DataDir, $Wv2Dir, $ExportDir -Force | Out-Null

$FirewallRulesInstalled = $false
$EtwSessionStarted = $false
$AuditStartUtc = (Get-Date).ToUniversalTime()
$SidecarProc = $null
$AppProc = $null
$AllTrackedPids = New-Object System.Collections.Generic.List[int]

try {
    if ($IsAdmin) {
        $nonLoopbackRanges = @(
            "0.0.0.0-126.255.255.255",
            "128.0.0.0-255.255.255.255",
            "::2-ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff"
        )
        # Mark installed before the first New-NetFirewallRule so partial failures are always cleaned in finally.
        $FirewallRulesInstalled = $true
        foreach ($bin in $TargetBinaries) {
            $leaf = Split-Path -Leaf $bin
            foreach ($proto in @("TCP", "UDP")) {
                $ruleName = "FUSE-ZeroEgress-$RunId-$leaf-$proto-" + [Guid]::NewGuid().ToString("N").Substring(0, 6)
                New-NetFirewallRule `
                    -DisplayName $ruleName `
                    -Group $RuleGroup `
                    -Direction Outbound `
                    -Action Block `
                    -Protocol $proto `
                    -Program $bin `
                    -RemoteAddress $nonLoopbackRanges `
                    -Profile Any `
                    -Enabled True | Out-Null
            }
        }
        Write-Host "Installed outbound non-loopback Windows Firewall block rules (Group=$RuleGroup) for $($TargetBinaries.Count) executable(s)."

        if (Test-Path -LiteralPath $LogmanPath -PathType Leaf) {
            Invoke-NativeAllowStderr {
                & $LogmanPath create trace $EtwSession -p "Microsoft-Windows-TCPIP" 0xffffffffffffffff 0x5 -o $EtwEtlPath -ets | Out-Null
            }
            if ($LASTEXITCODE -eq 0) {
                $EtwSessionStarted = $true
                Write-Host "Started ETW Microsoft-Windows-TCPIP session: $EtwSession"
            } elseif ($RequireFirewallAudit) {
                throw "Failed to start ETW Microsoft-Windows-TCPIP session '$EtwSession' (logman exit=$LASTEXITCODE)."
            }
        } elseif ($RequireFirewallAudit) {
            throw "logman.exe not found at '$LogmanPath'; cannot run ETW Microsoft-Windows-TCPIP audit under -RequireFirewallAudit."
        }
    } else {
        Write-Warning "Running without Administrator privileges: using live TCP/UDP socket-table auditing only. Re-run elevated with -RequireFirewallAudit for kernel Windows Firewall + ETW Microsoft-Windows-TCPIP enforcement."
    }

    # 1. Start sidecar on 127.0.0.1 ephemeral port with zero-bytecode and offline settings.
    $Token = [Guid]::NewGuid().ToString("N")
    $Psi = New-Object System.Diagnostics.ProcessStartInfo
    $Psi.FileName = $PythonExe
    $Psi.Arguments = "-m fused_engine --port 0"
    $Psi.WorkingDirectory = $WorkDir
    $Psi.UseShellExecute = $false
    $Psi.CreateNoWindow = $true
    $Psi.RedirectStandardOutput = $true
    $Psi.RedirectStandardError = $true
    $Psi.EnvironmentVariables["FUSED_TOKEN"] = $Token
    $Psi.EnvironmentVariables["FUSE_RESOURCES_DIR"] = $ResourcesDir
    $Psi.EnvironmentVariables["FUSE_LOG_DIR"] = $LogsDir
    $Psi.EnvironmentVariables["FUSED_DATA_DIR"] = $DataDir
    $Psi.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1"
    $Psi.EnvironmentVariables["PYTHONUTF8"] = "1"
    $Psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1"
    $Psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1"
    if ($HasStagedBundle) {
        $Psi.EnvironmentVariables["FUSED_APPDIR"] = $ResolvedStageDir
    }

    $SidecarProc = [System.Diagnostics.Process]::Start($Psi)
    [void]$AllTrackedPids.Add($SidecarProc.Id)
    Register-PidInfo -ProcessId $SidecarProc.Id
    $ErrTask = $SidecarProc.StandardError.ReadToEndAsync()

    $ReadyPort = $null
    $ReadySw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($ReadySw.ElapsedMilliseconds -lt 20000) {
        $Rem = [int](20000 - $ReadySw.ElapsedMilliseconds)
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
        throw "Sidecar failed to emit FUSED_READY within 20s. Stderr: $ErrText"
    }
    $null = $SidecarProc.StandardOutput.ReadToEndAsync()

    $BaseUrl = "http://127.0.0.1:$ReadyPort/api/v1"
    $Headers = @{ Authorization = "Bearer $Token" }
    $Tracked = @($AllTrackedPids.ToArray())

    # 2. Full end-to-end offline workflow exercising every stage.
    Write-Host "[1/12] Create project & ingest preset dataset (fake_1000)..."
    Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/projects/create" -Headers $Headers -Body @{
        name = "ZeroEgressSmoke"
        path = $ProjectDir
        seed = 42
    } | Out-Null
    $loadResp = Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/projects/datasets/fake_1000/load" -Headers $Headers
    $sourceName = if ($loadResp.sources -and @($loadResp.sources).Count -gt 0) {
        [string](@($loadResp.sources)[0])
    } else {
        "fake_1000"
    }
    Assert-ZeroNonLoopbackSockets -TrackedPids $Tracked -StageLabel "ingest"

    Write-Host "[2/12] Profile ($sourceName)..."
    $profResp = Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/profile?source_name=$sourceName" -Headers $Headers
    if ($profResp.PSObject.Properties["job_id"] -and $profResp.job_id) {
        Wait-FuseJob -BaseUrl $BaseUrl -JobId $profResp.job_id -Headers $Headers -TrackedPids $Tracked -StageLabel "profile" -MaxWaitSec $TimeoutSec | Out-Null
    }

    Write-Host "[3/12] Normalize ($sourceName)..."
    $normResp = Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/normalize" -Headers $Headers -Body @{
        source_name = $sourceName
    }
    if ($normResp.PSObject.Properties["job_id"] -and $normResp.job_id) {
        Wait-FuseJob -BaseUrl $BaseUrl -JobId $normResp.job_id -Headers $Headers -TrackedPids $Tracked -StageLabel "normalize" -MaxWaitSec $TimeoutSec | Out-Null
    }

    Write-Host "[4/12] Metablocking..."
    Invoke-FuseApi -Method "Put" -Uri "$BaseUrl/blocking/metablocking" -Headers $Headers -Body @{
        enabled = $true
        top_k   = 10
    } | Out-Null
    Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/blocking/metablocking/preview" -Headers $Headers -Body @{
        enabled = $true
    } | Out-Null
    Assert-ZeroNonLoopbackSockets -TrackedPids $Tracked -StageLabel "metablocking"

    Write-Host "[5/12] Train EM model..."
    $trainResp = Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/training/run" -Headers $Headers -Body @{
        seed = 42
    }
    if ($trainResp.PSObject.Properties["job_id"] -and $trainResp.job_id) {
        Wait-FuseJob -BaseUrl $BaseUrl -JobId $trainResp.job_id -Headers $Headers -TrackedPids $Tracked -StageLabel "train" -MaxWaitSec $TimeoutSec | Out-Null
    }
    $models = Invoke-FuseApi -Method "Get" -Uri "$BaseUrl/training/models" -Headers $Headers
    $modelVer = [string](@($models.rows)[0].version)
    $modelVerNum = $modelVer -replace '^v', ''

    Write-Host "[6/12] Predict (model $modelVer)..."
    $predResp = Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/predict" -Headers $Headers -Body @{
        model_version = $modelVer
    }
    if ($predResp.PSObject.Properties["job_id"] -and $predResp.job_id) {
        Wait-FuseJob -BaseUrl $BaseUrl -JobId $predResp.job_id -Headers $Headers -TrackedPids $Tracked -StageLabel "predict" -MaxWaitSec $TimeoutSec | Out-Null
    }

    Write-Host "[7/12] Cluster..."
    $clustResp = Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/predict/cluster" -Headers $Headers -Body @{
        model_version = $modelVer
    }
    if ($clustResp.PSObject.Properties["job_id"] -and $clustResp.job_id) {
        Wait-FuseJob -BaseUrl $BaseUrl -JobId $clustResp.job_id -Headers $Headers -TrackedPids $Tracked -StageLabel "cluster" -MaxWaitSec $TimeoutSec | Out-Null
    }

    Write-Host "[8/12] SLT Review (label set, round, oracle auto-label, SLT ticket)..."
    $lsResp = Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/review/label-sets" -Headers $Headers -Body @{
        name = "ZeroEgressLabels"
        kind = "simulation"
    }
    $roundResp = Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/review/rounds" -Headers $Headers -Body @{
        label_set_id = [string]$lsResp.id
        sample_size  = 5
    }
    $roundId = [string]$roundResp.id
    Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/review/rounds/$roundId/auto-label" -Headers $Headers | Out-Null
    $ticketResp = Invoke-FuseApi -Method "Get" -Uri "$BaseUrl/review/tool-ticket?model_version=$modelVer" -Headers $Headers
    $sltHtml = Invoke-WebRequest -Method Get -Uri "$BaseUrl/review/tool/$($ticketResp.ticket_id)" -UseBasicParsing -TimeoutSec 20
    if ([int]$sltHtml.StatusCode -ne 200) {
        throw "SLT tool endpoint returned HTTP $($sltHtml.StatusCode)"
    }
    Assert-ZeroNonLoopbackSockets -TrackedPids $Tracked -StageLabel "slt-review"

    Write-Host "[9/12] Incremental match..."
    $incrCsv = "unique_id,first_name,surname,dob,city,email`n990001,Robert,Alan,1971-06-24,London,robert.alan@example.invalid`n"
    [System.IO.File]::WriteAllText($IncrCsvPath, $incrCsv, (New-Object System.Text.UTF8Encoding($false)))
    $incrResp = Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/outputs/incremental" -Headers $Headers -Body @{
        source_name   = $sourceName
        file_path     = $IncrCsvPath
        model_version = $modelVer
    }
    if ($incrResp.PSObject.Properties["job_id"] -and $incrResp.job_id) {
        Wait-FuseJob -BaseUrl $BaseUrl -JobId $incrResp.job_id -Headers $Headers -TrackedPids $Tracked -StageLabel "incremental" -MaxWaitSec $TimeoutSec | Out-Null
    }

    Write-Host "[10/12] Survivorship golden-records export..."
    Invoke-FuseApi -Method "Get" -Uri "$BaseUrl/outputs/survivorship" -Headers $Headers | Out-Null
    $goldenOut = Join-Path $ExportDir "golden_records.parquet"
    $expResp = Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/outputs/export" -Headers $Headers -Body @{
        destination_path  = $goldenOut
        export_type       = "golden_records"
        format            = "parquet"
        model_version     = $modelVer
        sanitize_formulas = $true
    }
    if ($expResp.PSObject.Properties["job_id"] -and $expResp.job_id) {
        Wait-FuseJob -BaseUrl $BaseUrl -JobId $expResp.job_id -Headers $Headers -TrackedPids $Tracked -StageLabel "survivorship-export" -MaxWaitSec $TimeoutSec | Out-Null
    }
    if (-not (Test-Path -LiteralPath $goldenOut -PathType Leaf)) {
        throw "Expected survivorship export file missing: $goldenOut"
    }

    Write-Host "[11/12] SQL Console..."
    $sqlResp = Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/queries/execute" -Headers $Headers -Body @{
        sql   = "SELECT COUNT(*) AS cluster_rows FROM clusters_v$modelVerNum"
        limit = 10
    }
    if ($null -eq $sqlResp) {
        throw "SQL Console returned empty response"
    }
    Assert-ZeroNonLoopbackSockets -TrackedPids $Tracked -StageLabel "sql-console"

    Write-Host "[12/12] Vega charts..."
    foreach ($chartKind in @("match_weights", "m_u_parameters")) {
        $chart = Invoke-FuseApi -Method "Get" -Uri "$BaseUrl/charts/${chartKind}?model_version=$modelVer" -Headers $Headers
        if ($null -eq $chart) {
            throw "Vega chart '$chartKind' returned empty response"
        }
    }
    Assert-ZeroNonLoopbackSockets -TrackedPids $Tracked -StageLabel "vega-charts"

    Invoke-FuseApi -Method "Post" -Uri "$BaseUrl/system/shutdown" -Headers $Headers -RequestTimeoutSec 10 | Out-Null
    if (-not $SidecarProc.WaitForExit(5000)) {
        throw "Sidecar did not exit cleanly within 5s of shutdown"
    }

    # 3. If running against a staged portable bundle, also launch FUSE.exe + WebView2 and audit sockets.
    if ($HasStagedBundle -and $FuseExe) {
        Write-Host "[Desktop] Auditing FUSE.exe + WebView2 offline launch..."
        $AppPsi = New-Object System.Diagnostics.ProcessStartInfo
        $AppPsi.FileName = $FuseExe
        $AppPsi.WorkingDirectory = $ResolvedStageDir
        $AppPsi.UseShellExecute = $false
        $AppPsi.CreateNoWindow = $true
        $AppPsi.EnvironmentVariables["FUSE_LOG_DIR"] = $LogsDir
        $AppPsi.EnvironmentVariables["FUSED_DATA_DIR"] = $DataDir
        $AppPsi.EnvironmentVariables["WEBVIEW2_USER_DATA_FOLDER"] = $Wv2Dir
        $AppPsi.EnvironmentVariables["FUSE_RESOURCES_DIR"] = $ResourcesDir
        $AppPsi.EnvironmentVariables["FUSE_NONINTERACTIVE"] = "1"
        $AppProc = [System.Diagnostics.Process]::Start($AppPsi)
        [void]$AllTrackedPids.Add($AppProc.Id)

        $AppSw = [System.Diagnostics.Stopwatch]::StartNew()
        $observedStagedPy = $false
        while ($AppSw.ElapsedMilliseconds -lt 10000) {
            if ($AppProc.HasExited) {
                $errLogPath = Join-Path $LogsDir "startup_error.log"
                $panicLogPath = Join-Path $LogsDir "rust_panic.log"
                $errLog = if (Test-Path -LiteralPath $errLogPath) { Get-Content -LiteralPath $errLogPath -Raw } else { "<none>" }
                $panicLog = if (Test-Path -LiteralPath $panicLogPath) { Get-Content -LiteralPath $panicLogPath -Raw } else { "<none>" }
                throw "Staged FUSE.exe exited prematurely (code=$($AppProc.ExitCode)) during zero-egress desktop audit. startup_error.log=$errLog rust_panic.log=$panicLog"
            }
            $childPy = Get-StagedProcesses -RootDir $ResolvedStageDir -Names @("python")
            $appPids = New-Object System.Collections.Generic.List[int]
            [void]$appPids.Add($AppProc.Id)
            foreach ($cp in $childPy) {
                $observedStagedPy = $true
                [void]$appPids.Add($cp.Id)
                if (-not $AllTrackedPids.Contains($cp.Id)) { [void]$AllTrackedPids.Add($cp.Id) }
            }
            $scoped = Get-ScopedTrackedPids -ExplicitPids @($appPids.ToArray()) -Wv2DataDir $Wv2Dir
            foreach ($sp in $scoped) {
                if (-not $AllTrackedPids.Contains($sp)) { [void]$AllTrackedPids.Add($sp) }
            }
            Assert-ZeroNonLoopbackSockets -TrackedPids $scoped -StageLabel "desktop-webview2"
            if ($observedStagedPy -and $AppSw.ElapsedMilliseconds -ge 3000) { break }
            Start-Sleep -Milliseconds 200
        }
        $script:PidInfo.Values |
            Where-Object { $_ -like 'msedgewebview2.exe*' -and $_ -notmatch '--type=' } |
            ForEach-Object { Write-Host "[Desktop] WebView2 browser process: $_" }
        if (-not $observedStagedPy) {
            throw "Staged FUSE.exe did not spawn child python.exe within 10s during zero-egress desktop audit."
        }
        if (-not $AppProc.HasExited) {
            $AppProc.Kill()
            [void]$AppProc.WaitForExit(5000)
        }
    }

    # 4. Stop ETW session before post-run inspection, then audit Security 5152/5157 + ETW tcpip.etl.
    if ($EtwSessionStarted -and (Test-Path -LiteralPath $LogmanPath -PathType Leaf)) {
        Invoke-NativeAllowStderr { & $LogmanPath stop $EtwSession -ets | Out-Null }
        $EtwSessionStarted = $false
    }
    if ($IsAdmin) {
        Assert-ZeroEgressAuditLogs `
            -AuditStartUtc $AuditStartUtc `
            -TargetBinaries @($TargetBinaries.ToArray()) `
            -TrackedPids @($AllTrackedPids.ToArray()) `
            -EtwEtlPath $EtwEtlPath `
            -RequireEtwFile:$RequireFirewallAudit
    }

    Write-Host "Zero-egress smoke test PASSED (NFR-S1): 0 non-loopback TCP/UDP packets observed across all 12 offline workflow stages."
} finally {
    foreach ($p in @($AppProc, $SidecarProc)) {
        if ($p -and -not $p.HasExited) {
            try { $p.Kill() } catch {}
            try { [void]$p.WaitForExit(2000) } catch {}
        }
        if ($p) { $p.Dispose() }
    }
    if ($HasStagedBundle) {
        Stop-StagedProcesses -RootDir $ResolvedStageDir -Names @("FUSE", "python")
    }
    Stop-ScopedWebView2Processes -Wv2DataDir $Wv2Dir
    if ($EtwSessionStarted -and (Test-Path -LiteralPath $LogmanPath -PathType Leaf)) {
        Invoke-NativeAllowStderr { & $LogmanPath stop $EtwSession -ets | Out-Null }
        Invoke-NativeAllowStderr { & $LogmanPath delete $EtwSession | Out-Null }
    }
    if ($FirewallRulesInstalled) {
        Get-NetFirewallRule -Group $RuleGroup -ErrorAction SilentlyContinue | Remove-NetFirewallRule -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $RunRoot -Recurse -Force -ErrorAction SilentlyContinue
}
