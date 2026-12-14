# FUSE NSIS (.exe) & WiX (.msi) Installer Staging, Build & Compliance Verification Script
[CmdletBinding()]
param(
    [string]$StageDir = "dist\FUSE",
    [string]$DistDir = "dist",
    [string]$Version = "",
    [switch]$SkipBuild = $false,
    [switch]$VerifyOnly = $false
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
}

$RequiredComplianceFiles = @(
    "LICENSE",
    "THIRD_PARTY_NOTICES.txt",
    "docs\licenses.md",
    "sbom.cdx.json"
)

function Resolve-RepoPath([string]$ProjectRoot, [string]$InputPath) {
    if ([System.IO.Path]::IsPathRooted($InputPath)) {
        return [System.IO.Path]::GetFullPath($InputPath)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot $InputPath))
}

function Get-SevenZipExecutable {
    foreach ($candidate in @("7z", "7za", "C:\Program Files\7-Zip\7z.exe", "C:\Program Files (x86)\7-Zip\7z.exe")) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
    }
    return $null
}

function Assert-PeExecutable([string]$FilePath, [string]$Label) {
    if (-not (Test-Path -LiteralPath $FilePath -PathType Leaf)) {
        throw "Missing $Label at $FilePath"
    }
    $item = Get-Item -LiteralPath $FilePath
    if ($item.Length -le 1MB) {
        throw "$Label is unexpectedly small ($($item.Length) bytes <= 1 MB): $FilePath"
    }
    $header = New-Object byte[] 2
    $stream = [System.IO.File]::OpenRead($FilePath)
    try { [void]$stream.Read($header, 0, 2) } finally { $stream.Dispose() }
    if ($header[0] -ne 0x4D -or $header[1] -ne 0x5A) {
        throw "$Label does not start with valid MZ PE header bytes: $FilePath"
    }
}

function Assert-InstallerCompliance {
    [CmdletBinding()]
    param(
        [string]$Directory = "",
        [string]$MsiPath = "",
        [string]$NsisExePath = "",
        [switch]$CheckRuntime = $false,
        [switch]$RequireSevenZip = $false
    )

    if (-not [string]::IsNullOrWhiteSpace($Directory)) {
        if (-not (Test-Path -LiteralPath $Directory -PathType Container)) {
            throw "Compliance directory not found: $Directory"
        }
        foreach ($rel in $RequiredComplianceFiles) {
            $full = Join-Path $Directory $rel
            if (-not (Test-Path -LiteralPath $full -PathType Leaf) -or (Get-Item -LiteralPath $full).Length -le 0) {
                throw "Missing or empty compliance file '$rel' in $Directory"
            }
        }
        if ($CheckRuntime) {
            $pyExe = Join-Path $Directory "python\python.exe"
            $resDir = Join-Path $Directory "resources"
            if (-not (Test-Path -LiteralPath $pyExe -PathType Leaf)) {
                throw "Missing staged Python runtime '$pyExe'"
            }
            if (-not (Test-Path -LiteralPath $resDir -PathType Container)) {
                throw "Missing staged resources directory '$resDir'"
            }
        }
        Write-Host "Verified compliance files in directory: $Directory"
    }

    if (-not [string]::IsNullOrWhiteSpace($MsiPath)) {
        if (-not (Test-Path -LiteralPath $MsiPath -PathType Leaf)) {
            throw "Missing WiX MSI installer: $MsiPath"
        }
        $msiExtractDir = Join-Path $env:TEMP ("fuse-msi-verify-" + [Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Path $msiExtractDir -Force | Out-Null
        try {
            $resolvedMsi = (Resolve-Path -LiteralPath $MsiPath).Path
            $cleanExtractDir = [System.IO.Path]::GetFullPath($msiExtractDir).TrimEnd('\')
            if ($resolvedMsi.Contains('"') -or $cleanExtractDir.Contains('"')) {
                throw "MSI or extraction path must not contain double quotes."
            }
            $msiexecPath = Join-Path ([Environment]::SystemDirectory) "msiexec.exe"
            $msiArgs = '/a "{0}" /qn TARGETDIR="{1}"' -f $resolvedMsi, $cleanExtractDir
            $msiProc = Start-Process -FilePath $msiexecPath -ArgumentList $msiArgs -Wait -PassThru -NoNewWindow
            if ($msiProc.ExitCode -ne 0) {
                throw "msiexec /a administrative unpack failed for $MsiPath (exit=$($msiProc.ExitCode))"
            }
            $allFiles = @(
                Get-ChildItem -LiteralPath $msiExtractDir -Recurse -File |
                    ForEach-Object { $_.FullName.Substring($msiExtractDir.Length).TrimStart('\', '/') -replace '/', '\' }
            )
            foreach ($rel in ($RequiredComplianceFiles + @("FUSE.exe", "python\python.exe"))) {
                $matched = $allFiles | Where-Object {
                    $_.Equals($rel, [System.StringComparison]::OrdinalIgnoreCase) -or
                    $_.EndsWith("\$rel", [System.StringComparison]::OrdinalIgnoreCase)
                } | Select-Object -First 1
                if (-not $matched) {
                    throw "WiX MSI '$MsiPath' administrative unpack missing required payload entry '$rel'"
                }
            }
            Write-Host "Verified WiX MSI payload via msiexec /a: $MsiPath"
        } finally {
            Remove-Item -LiteralPath $msiExtractDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    if (-not [string]::IsNullOrWhiteSpace($NsisExePath)) {
        Assert-PeExecutable -FilePath $NsisExePath -Label "NSIS installer"
        $sevenZip = Get-SevenZipExecutable
        if ($sevenZip) {
            $listing = Invoke-NativeAllowStderr { & $sevenZip l -slt $NsisExePath } | Out-String
            if ($LASTEXITCODE -ne 0) {
                throw "7-Zip failed to inspect NSIS installer payload: $NsisExePath"
            }
            $archivePaths = @(
                $listing -split "`r?`n" |
                    Where-Object { $_ -match '^Path\s*=\s*(.+)$' } |
                    ForEach-Object { ($Matches[1].Trim()) -replace '/', '\' }
            )
            foreach ($rel in ($RequiredComplianceFiles + @("FUSE.exe", "python\python.exe"))) {
                $matched = $archivePaths | Where-Object {
                    $_.Equals($rel, [System.StringComparison]::OrdinalIgnoreCase) -or
                    $_.EndsWith("\$rel", [System.StringComparison]::OrdinalIgnoreCase)
                } | Select-Object -First 1
                if (-not $matched) {
                    throw "NSIS installer '$NsisExePath' missing required payload entry '$rel'"
                }
            }
            Write-Host "Verified NSIS payload via 7-Zip: $NsisExePath"
        } elseif ($RequireSevenZip -or ($env:CI -eq "true") -or ($env:GITHUB_ACTIONS -eq "true")) {
            throw "7-Zip not found on PATH; cannot verify NSIS installer payload for $NsisExePath"
        } else {
            Write-Warning "7-Zip not found on PATH; verified NSIS PE header/size and relied on staging compliance check for $NsisExePath"
        }
    }
}

function Find-VersionedInstaller {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][string[]]$BundleRoots,
        [Parameter(Mandatory = $true)][ValidateSet("nsis", "msi")][string]$Subdir,
        [Parameter(Mandatory = $true)][string]$Extension,
        [Parameter(Mandatory = $true)][string[]]$AcceptedVersions
    )

    $patterns = @(
        $AcceptedVersions |
            Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
            Select-Object -Unique |
            ForEach-Object {
                $esc = [regex]::Escape($_)
                "(?i)(?:^|[_-])$esc(?:$|[_]|-(?!rc\d)|(?=\.$Extension$))"
            }
    )
    $candidates = @(
        $BundleRoots |
            ForEach-Object { Join-Path $_ $Subdir } |
            Where-Object { Test-Path -LiteralPath $_ -PathType Container } |
            ForEach-Object { Get-ChildItem -LiteralPath $_ -Filter "*.$Extension" -File } |
            Where-Object {
                $name = $_.Name
                ($patterns | Where-Object { $name -match $_ } | Select-Object -First 1) -ne $null
            }
    )
    if ($candidates.Count -eq 0) {
        return $null
    }
    if ($candidates.Count -gt 1) {
        $paths = ($candidates | ForEach-Object { $_.FullName }) -join ", "
        throw "Multiple .$Extension installers matched version(s) [$($AcceptedVersions -join ', ')]: $paths"
    }
    return $candidates[0]
}

function Write-Sha256Sidecar([string]$FilePath) {
    $hash = (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
    $name = [System.IO.Path]::GetFileName($FilePath)
    [System.IO.File]::WriteAllText(
        "$FilePath.sha256",
        "$hash  $name`n",
        (New-Object System.Text.UTF8Encoding($false))
    )
}

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$TauriDir = Join-Path $ProjectRoot "apps\desktop\src-tauri"
$BaseTauriConfPath = Join-Path $TauriDir "tauri.conf.json"
$InstallerConfPath = Join-Path $TauriDir "tauri.installer.conf.json"

if (-not (Test-Path -LiteralPath $BaseTauriConfPath -PathType Leaf)) {
    throw "Missing Tauri config: $BaseTauriConfPath"
}
if (-not (Test-Path -LiteralPath $InstallerConfPath -PathType Leaf)) {
    throw "Missing Tauri installer overlay config: $InstallerConfPath"
}

if ([string]::IsNullOrWhiteSpace($Version)) {
    $baseConf = Get-Content -LiteralPath $BaseTauriConfPath -Raw | ConvertFrom-Json
    $Version = [string]$baseConf.version
}
if ($Version -notmatch '^\d+\.\d+\.\d+([-.][0-9A-Za-z.]+)?$') {
    throw "Invalid version string: '$Version'"
}

$ResolvedStageDir = Resolve-RepoPath -ProjectRoot $ProjectRoot -InputPath $StageDir
$ResolvedDistDir = Resolve-RepoPath -ProjectRoot $ProjectRoot -InputPath $DistDir
$NsisOut = Join-Path $ResolvedDistDir "FUSE-$Version-win-x64-setup.exe"
$MsiOut = Join-Path $ResolvedDistDir "FUSE-$Version-win-x64.msi"

if ($VerifyOnly) {
    $dirArg = if (Test-Path -LiteralPath $ResolvedStageDir -PathType Container) { $ResolvedStageDir } else { "" }
    Assert-InstallerCompliance -Directory $dirArg -MsiPath $MsiOut -NsisExePath $NsisOut -CheckRuntime:([bool]$dirArg) -RequireSevenZip
    Write-Host "Installer verification succeeded for FUSE $Version."
    exit 0
}

Assert-InstallerCompliance -Directory $ResolvedStageDir -CheckRuntime

$InstallerStage = Join-Path $TauriDir "installer-stage"
$WixOverlayPath = $null
try {
    if (Test-Path -LiteralPath $InstallerStage) {
        Remove-Item -LiteralPath $InstallerStage -Recurse -Force
    }
    New-Item -ItemType Directory -Path (Join-Path $InstallerStage "docs") -Force | Out-Null

    Copy-Item -LiteralPath (Join-Path $ResolvedStageDir "python") -Destination (Join-Path $InstallerStage "python") -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $ResolvedStageDir "resources") -Destination (Join-Path $InstallerStage "resources") -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $ResolvedStageDir "sbom.cdx.json") -Destination (Join-Path $InstallerStage "sbom.cdx.json") -Force
    Copy-Item -LiteralPath (Join-Path $ResolvedStageDir "LICENSE") -Destination (Join-Path $InstallerStage "LICENSE") -Force
    Copy-Item -LiteralPath (Join-Path $ResolvedStageDir "THIRD_PARTY_NOTICES.txt") -Destination (Join-Path $InstallerStage "THIRD_PARTY_NOTICES.txt") -Force
    Copy-Item -LiteralPath (Join-Path $ResolvedStageDir "docs\licenses.md") -Destination (Join-Path $InstallerStage "docs\licenses.md") -Force

    Assert-InstallerCompliance -Directory $InstallerStage -CheckRuntime

    if (-not $SkipBuild) {
        $stagedExe = Join-Path $ResolvedStageDir "FUSE.exe"
        Assert-PeExecutable -FilePath $stagedExe -Label "Staged FUSE.exe"
        $workspaceReleaseDir = Join-Path $ProjectRoot "target\release"
        New-Item -ItemType Directory -Path $workspaceReleaseDir -Force | Out-Null
        Copy-Item -LiteralPath $stagedExe -Destination (Join-Path $workspaceReleaseDir "FUSE.exe") -Force
        $localReleaseDir = Join-Path $TauriDir "target\release"
        if (Test-Path -LiteralPath $localReleaseDir -PathType Container) {
            Copy-Item -LiteralPath $stagedExe -Destination (Join-Path $localReleaseDir "FUSE.exe") -Force
        }

        $wixVersion = $null
        $tauriBundleArgs = @("--config", "src-tauri/tauri.installer.conf.json")
        if ($Version -match '^(\d+\.\d+\.\d+)-rc([1-9]\d*)$') {
            $wixVersion = "$($Matches[1]).$($Matches[2])"
            $WixOverlayPath = Join-Path $TauriDir ".tauri.wix-rc-overlay.tmp.json"
            $overlayJson = "{`"bundle`":{`"windows`":{`"wix`":{`"version`":`"$wixVersion`"}}}}"
            [System.IO.File]::WriteAllText($WixOverlayPath, $overlayJson, (New-Object System.Text.UTF8Encoding($false)))
            $tauriBundleArgs += @("--config", "src-tauri/.tauri.wix-rc-overlay.tmp.json")
        }
        $tauriBundleArgs += @("--bundles", "nsis,msi", "--no-binary-patching")
        $pnpmCmd = Get-Command "pnpm.cmd" -ErrorAction SilentlyContinue
        $pnpmExe = if ($pnpmCmd) { $pnpmCmd.Source } else { "pnpm" }
        Invoke-NativeAllowStderr {
            & $pnpmExe --dir (Join-Path $ProjectRoot "apps\desktop") exec tauri bundle @tauriBundleArgs
        }
        if ($LASTEXITCODE -ne 0) {
            throw "tauri bundle (nsis,msi) failed with exit code $LASTEXITCODE"
        }

        $bundleRoots = @(
            (Join-Path $TauriDir "target\release\bundle"),
            (Join-Path $ProjectRoot "target\release\bundle")
        )
        $nsisBuilt = Find-VersionedInstaller -BundleRoots $bundleRoots -Subdir "nsis" -Extension "exe" -AcceptedVersions @($Version)
        $msiVersions = if ($wixVersion) { @($Version, $wixVersion) } else { @($Version) }
        $msiBuilt = Find-VersionedInstaller -BundleRoots $bundleRoots -Subdir "msi" -Extension "msi" -AcceptedVersions $msiVersions

        if (-not $nsisBuilt) { throw "Produced NSIS .exe installer for version '$Version' not found under target/release/bundle/nsis" }
        if (-not $msiBuilt) { throw "Produced WiX .msi installer for version '$Version' not found under target/release/bundle/msi" }

        New-Item -ItemType Directory -Path $ResolvedDistDir -Force | Out-Null
        Copy-Item -LiteralPath $nsisBuilt.FullName -Destination $NsisOut -Force
        Copy-Item -LiteralPath $msiBuilt.FullName -Destination $MsiOut -Force

        Assert-InstallerCompliance -MsiPath $MsiOut -NsisExePath $NsisOut -RequireSevenZip
        Write-Sha256Sidecar -FilePath $NsisOut
        Write-Sha256Sidecar -FilePath $MsiOut
        Write-Host "Built and verified installers:`n  $NsisOut`n  $MsiOut"
    } else {
        Write-Host "Staging compliance passed (-SkipBuild set; skipped tauri installer build)."
    }
} finally {
    if ($WixOverlayPath -and (Test-Path -LiteralPath $WixOverlayPath)) {
        Remove-Item -LiteralPath $WixOverlayPath -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path -LiteralPath $InstallerStage) {
        Remove-Item -LiteralPath $InstallerStage -Recurse -Force -ErrorAction SilentlyContinue
    }
}
