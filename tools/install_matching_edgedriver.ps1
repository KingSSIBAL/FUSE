<#
.SYNOPSIS
    CI-only: install the msedgedriver that matches the installed WebView2 runtime and put it first on PATH.
.DESCRIPTION
    Runner images can ship an Edge driver one major version ahead of the WebView2 runtime, which makes
    WebDriver fail with "only supports Microsoft Edge version N". Downloads the exact driver version,
    falling back to the latest driver release for the same major version.
#>
[CmdletBinding()]
param([string]$DestDir = (Join-Path $env:RUNNER_TEMP "msedgedriver"))

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$appRoot = Join-Path ${env:ProgramFiles(x86)} "Microsoft\EdgeWebView\Application"
$version = Get-ChildItem -LiteralPath $appRoot -Directory |
    Where-Object { $_.Name -match '^\d+\.\d+\.\d+\.\d+$' } |
    ForEach-Object { [version]$_.Name } |
    Sort-Object -Descending |
    Select-Object -First 1
if (-not $version) { throw "No WebView2 runtime found under $appRoot" }
Write-Host "WebView2 runtime version: $version"

New-Item -ItemType Directory -Force -Path $DestDir | Out-Null
$zip = Join-Path $DestDir "edgedriver_win64.zip"
$base = "https://msedgedriver.microsoft.com"
try {
    Invoke-WebRequest -Uri "$base/$version/edgedriver_win64.zip" -OutFile $zip
} catch {
    $latest = (Invoke-WebRequest -Uri "$base/LATEST_RELEASE_$($version.Major)_WINDOWS").Content
    $latest = ($latest -replace '[^\d\.]', '').Trim()
    if ($latest -notmatch '^\d+\.\d+\.\d+\.\d+$') { throw "Unexpected LATEST_RELEASE response: '$latest'" }
    Write-Host "Exact driver $version unavailable; using $latest"
    Invoke-WebRequest -Uri "$base/$latest/edgedriver_win64.zip" -OutFile $zip
}
Expand-Archive -LiteralPath $zip -DestinationPath $DestDir -Force
$exe = Join-Path $DestDir "msedgedriver.exe"
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "msedgedriver.exe missing after extraction" }
& $exe --version
if ($env:GITHUB_PATH) { $DestDir | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append }
