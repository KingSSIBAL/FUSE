# FUSE Portable Distribution Build Script (S-13, P-15, NFR-D1, NFR-D3)
[CmdletBinding()]
param(
    [string]$DistDir = "dist",
    [string]$WebView2Dir = $null,
    [switch]$SkipCargo = $false,
    [switch]$SkipWheelhouse = $false,
    [switch]$AllowVenvFallback = $false,
    [switch]$RunTauriDriver = $false,
    [switch]$EnablePortableMode = $false,
    [switch]$BuildInstallers = $false,
    [switch]$SignArtifacts = $false,
    [switch]$RequireSignature = $false,
    [switch]$RunReadOnlySmoke = $false,
    [switch]$RunE2ETauri = $false
)
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false

. (Join-Path $PSScriptRoot "portable_helpers.ps1")

if ($AllowVenvFallback -and $env:CI -eq 'true') { throw "-AllowVenvFallback is forbidden in CI" }

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PackageJsonPath = Join-Path $ProjectRoot "package.json"
if (-not (Test-Path -LiteralPath $PackageJsonPath -PathType Leaf)) { throw "Missing package.json: $PackageJsonPath" }
$Version = [string](Get-Content -LiteralPath $PackageJsonPath -Raw | ConvertFrom-Json).version
if ($Version -notmatch '^\d+\.\d+\.\d+$') { throw "Invalid semver in package.json: '$Version'" }

$PinsPath = Join-Path $PSScriptRoot "pins.toml"
foreach ($dir in @("engine", "apps\desktop", "resources", "tools")) {
    if (-not (Test-Path (Join-Path $ProjectRoot $dir))) { throw "Missing directory: $dir" }
}

$PinsManifest = Read-StrictPinsManifest -PinsPath $PinsPath
$PythonEmbedUrl = $PinsManifest.PythonEmbedUrl
$PythonEmbedSha256 = $PinsManifest.PythonEmbedSha256
Assert-PinnedResources -ProjectRoot $ProjectRoot -PinnedFiles $PinsManifest.PinnedFiles

$ResolvedDist = [System.IO.Path]::GetFullPath($(if ([System.IO.Path]::IsPathRooted($DistDir)) { $DistDir } else { Join-Path $ProjectRoot $DistDir }))
$StageDir = Join-Path $ResolvedDist "FUSE"
if (Test-Path $StageDir) {
    Stop-StagedProcesses -RootDir $StageDir -Names @("FUSE", "python")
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

Copy-Item -LiteralPath (Join-Path $ProjectRoot "LICENSE") -Destination (Join-Path $StageDir "LICENSE") -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "THIRD_PARTY_NOTICES.txt") -Destination (Join-Path $StageDir "THIRD_PARTY_NOTICES.txt") -Force
New-Item -ItemType Directory -Path (Join-Path $StageDir "docs") -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $ProjectRoot "docs\licenses.md") -Destination (Join-Path $StageDir "docs\licenses.md") -Force

Set-Content -Path (Join-Path $StageDir "README-FIRST-RUN.txt") -Encoding UTF8 -Value @"
FUSE: Offline Entity-Resolution Workbench
1. Double-click FUSE.exe to launch (runs 100% offline).
2. Projects and global settings live in %APPDATA%\FUSE. To run in self-contained USB/portable mode with zero host writes, create an empty portable.flag file beside FUSE.exe (all data, logs, and WebView2 state will stay inside .\data\).
3. Licensed under GPL-3.0-or-later (see LICENSE, THIRD_PARTY_NOTICES.txt, and docs\licenses.md).
4. Complete Corresponding Source and build scripts: https://github.com/KingSSIBAL/FUSE (see THIRD_PARTY_NOTICES.txt and sbom.cdx.json).
"@
if ($EnablePortableMode) {
    Set-Content -Path (Join-Path $StageDir "portable.flag") -Encoding UTF8 -Value "Portable mode enabled: FUSE stores data, logs, and WebView2 state inside .\data\."
}

$PythonTargetDir = Join-Path $StageDir "python"
New-Item -ItemType Directory -Path $PythonTargetDir -Force | Out-Null
$VenvPy = Join-Path $ProjectRoot "engine\.venv\Scripts\python.exe"
$EmbedPy = Join-Path $PythonTargetDir "python.exe"
$UsedUnpinnedPythonFallback = $false

if (-not $SkipWheelhouse) {
    $PyZipName = [System.IO.Path]::GetFileName(([uri]$PythonEmbedUrl).AbsolutePath)
    if ([string]::IsNullOrWhiteSpace($PyZipName)) {
        throw "Could not derive Python embed archive filename from PythonEmbedUrl: $PythonEmbedUrl"
    }
    $DefaultPyZip = Join-Path $ProjectRoot "tools\$PyZipName"
    $PyZip = @($DefaultPyZip, (Join-Path $ProjectRoot "resources\$PyZipName"), (Join-Path $env:TEMP $PyZipName)) |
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
        $VenvVer = (Invoke-NativeAllowStderr { & $VenvPy -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" } | Out-String).Trim()
        if ($LASTEXITCODE -ne 0 -or $VenvVer -ne "3.12") {
            throw "Python 3.12 required for portable fallback, found '$VenvVer' at $VenvPy"
        }
        Write-Warning "Using unpinned host Python 3.12 fallback ($VenvPy); supply $PyZipName for S-13 SHA-256 verification."
        $BasePyDir = (Invoke-NativeAllowStderr { & $VenvPy -c "import sys; print(sys.base_prefix)" } | Out-String).Trim()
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
        throw "Missing $PyZipName and $VenvPy"
    }
    Set-Content -Path "$PythonTargetDir\python312._pth" -Value ("python312.zip`r`nDLLs`r`nLib`r`n.`r`nLib\site-packages`r`nimport site") -Encoding ASCII
    $RuntimeReqs = Join-Path $StageDir "requirements.runtime.txt"
    Invoke-NativeAllowStderr { & uv export --quiet --frozen --offline --no-dev --no-emit-project --python 3.12 --directory "$ProjectRoot\engine" -o $RuntimeReqs }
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
            Invoke-NativeAllowStderr { & uv @PipArgs --offline --no-index --find-links $Wh }
        } else {
            Invoke-NativeAllowStderr { & uv @PipArgs --offline *>$null }
            if ($LASTEXITCODE -ne 0) {
                Invoke-NativeAllowStderr { & uv @PipArgs }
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
Invoke-NativeAllowStderr { & uv run --frozen --offline --directory (Join-Path $ProjectRoot "engine") python (Join-Path $ProjectRoot "tools\generate_sbom.py") @SbomArgs }
if ($LASTEXITCODE -ne 0) { throw "generate_sbom.py failed" }

$StagePkg = "$PythonTargetDir\Lib\site-packages\fused_engine"
$SrcPkg = (Resolve-Path (Join-Path $ProjectRoot "engine\src\fused_engine")).Path
if (Test-Path $StagePkg) { Remove-Item -Recurse -Force $StagePkg }
Copy-Item -LiteralPath $SrcPkg -Destination $StagePkg -Recurse -Force
Get-ChildItem -Path "$PythonTargetDir\Lib\site-packages" -Directory -Recurse -Filter "__pycache__" -Force -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
Get-ChildItem -Path "$PythonTargetDir\Lib\site-packages" -Recurse -Include "*.pyc", "*.pyo" -File -Force -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
$CompilerPy = if (Test-Path $EmbedPy) { $EmbedPy } else { $VenvPy }
if (Test-Path $CompilerPy) {
    Invoke-NativeAllowStderr { & $CompilerPy -m compileall --invalidation-mode unchecked-hash -q -s "$PythonTargetDir\Lib\site-packages" "$PythonTargetDir\Lib\site-packages" }
    if ($LASTEXITCODE -ne 0) { throw "compileall failed" }
}

if (-not $SkipCargo) {
    Push-Location "$ProjectRoot\apps\desktop"
    try {
        Invoke-NativeAllowStderr { & pnpm exec -- tauri build --no-bundle -- --locked }
        if ($LASTEXITCODE -ne 0) { throw "tauri build failed" }
    } finally { Pop-Location }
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

if ($SignArtifacts) {
    $SignScript = Join-Path $PSScriptRoot "sign_artifacts.ps1"
    $global:LASTEXITCODE = 0
    $SignExeParams = @{ Paths = @($StagedExe) }
    if ($RequireSignature) { $SignExeParams["RequireSignature"] = $true }
    & $SignScript @SignExeParams
    if ($LASTEXITCODE -ne 0) { throw "sign_artifacts.ps1 failed on $StagedExe (exit=$LASTEXITCODE)" }
    if ($Exe -and ($Exe -ne $StagedExe) -and (Test-Path -LiteralPath $Exe -PathType Leaf)) {
        Copy-Item -LiteralPath $StagedExe -Destination $Exe -Force
    }
}

Invoke-SidecarSmokeTest -EmbedPy $EmbedPy -StageDir $StageDir
Invoke-DesktopJobObjectSmokeTest -StagedExe $StagedExe -StageDir $StageDir
if ($RunTauriDriver) {
    Invoke-WebDriverSmokeTest -StagedExe $StagedExe -StageDir $StageDir -EmbedPy $EmbedPy
}
if ($RunReadOnlySmoke) {
    & (Join-Path $PSScriptRoot "smoke_readonly_ntfs.ps1") -StageDir $StageDir
}
if ($RunE2ETauri) {
    & (Join-Path $PSScriptRoot "run_e2e_tauri.ps1") -ExePath $StagedExe -StageDir $StageDir -RequireDriver
}

$VersionedSbomPath = Join-Path $ResolvedDist "FUSE-$Version-sbom.cdx.json"
Copy-Item -LiteralPath (Join-Path $StageDir "sbom.cdx.json") -Destination $VersionedSbomPath -Force

$ZipPath = Join-Path $ResolvedDist "FUSE-$Version-win-x64.zip"
$ZipBuilderPy = if (Test-Path $EmbedPy) { $EmbedPy } else { $VenvPy }
New-DeterministicPortableZip -StageDir $StageDir -ZipPath $ZipPath -ProjectRoot $ProjectRoot -ZipBuilderPy $ZipBuilderPy

if ($BuildInstallers) {
    & (Join-Path $PSScriptRoot "build_installers.ps1") -StageDir $StageDir -DistDir $ResolvedDist -Version $Version
    $NsisOut = Join-Path $ResolvedDist "FUSE-$Version-win-x64-setup.exe"
    $MsiOut = Join-Path $ResolvedDist "FUSE-$Version-win-x64.msi"
    if ($SignArtifacts) {
        $SignScript = Join-Path $PSScriptRoot "sign_artifacts.ps1"
        $global:LASTEXITCODE = 0
        $SignInstParams = @{ Paths = @($NsisOut, $MsiOut) }
        if ($RequireSignature) { $SignInstParams["RequireSignature"] = $true }
        & $SignScript @SignInstParams
        if ($LASTEXITCODE -ne 0) { throw "sign_artifacts.ps1 failed on installers (exit=$LASTEXITCODE)" }
    }
}

$ReleaseNotesPy = Join-Path $ProjectRoot "tools\release_notes.py"
Invoke-NativeAllowStderr { & $ZipBuilderPy $ReleaseNotesPy write-checksums --dist-dir $ResolvedDist --version $Version }
if ($LASTEXITCODE -ne 0) { throw "release_notes.py write-checksums failed (exit=$LASTEXITCODE)" }
