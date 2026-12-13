<#
.SYNOPSIS
    Signs and verifies Windows Authenticode signatures (RFC 3161 SHA-256) for FUSE release artifacts.
.DESCRIPTION
    Supports Azure Trusted Signing (AZURE_SIGNING_ENDPOINT, AZURE_SIGNING_ACCOUNT, AZURE_SIGNING_PROFILE)
    and PFX / certificate-store SignPath signing (FUSE_SIGNING_PFX_PATH or FUSE_SIGNING_CERT_THUMBPRINT).
    When no credentials are configured and -RequireSignature is not set, exits 0 with a [DRY-RUN] notice.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string[]]$Paths,

    [string]$TimestampUrl = "https://timestamp.digicert.com",

    [switch]$RequireSignature,

    [switch]$VerifyOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false

function Resolve-TargetPaths([string[]]$InputPaths) {
    $items = @($InputPaths)
    if ($items.Count -eq 0) {
        throw "At least one artifact path must be provided via -Paths."
    }
    $resolved = New-Object System.Collections.Generic.List[string]
    foreach ($p in $items) {
        if ([string]::IsNullOrWhiteSpace($p)) {
            throw "Empty path entry supplied in -Paths."
        }
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
            throw "Artifact file not found: $p"
        }
        $resolved.Add((Resolve-Path -LiteralPath $p).Path)
    }
    return $resolved.ToArray()
}

function Find-SignTool {
    $cmd = Get-Command "signtool.exe" -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $pf86 = ${env:ProgramFiles(x86)}
    if (-not [string]::IsNullOrWhiteSpace($pf86)) {
        $kitRoot = Join-Path $pf86 "Windows Kits\10\bin"
        if (Test-Path -LiteralPath $kitRoot -PathType Container) {
            $candidate = Get-ChildItem -LiteralPath $kitRoot -Filter "signtool.exe" -Recurse -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match '\\x64\\signtool\.exe$' } |
                Sort-Object FullName -Descending |
                Select-Object -First 1
            if ($candidate) {
                return $candidate.FullName
            }
        }
    }
    throw "signtool.exe not found on PATH or under Windows Kits 10."
}

function Find-AzureSigningDlib {
    if (-not [string]::IsNullOrWhiteSpace($env:AZURE_SIGNING_DLIB_PATH)) {
        if (-not (Test-Path -LiteralPath $env:AZURE_SIGNING_DLIB_PATH -PathType Leaf)) {
            throw "AZURE_SIGNING_DLIB_PATH does not point to an existing file."
        }
        return (Resolve-Path -LiteralPath $env:AZURE_SIGNING_DLIB_PATH).Path
    }
    $roots = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $roots.Add((Join-Path $env:LOCALAPPDATA "Microsoft\MicrosoftArtifactSigningClientTools"))
        $roots.Add((Join-Path $env:LOCALAPPDATA "Microsoft\MicrosoftTrustedSigningClientTools"))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $roots.Add((Join-Path $env:USERPROFILE ".nuget\packages\microsoft.trusted.signing.client"))
    }
    foreach ($root in $roots) {
        if (Test-Path -LiteralPath $root -PathType Container) {
            $found = Get-ChildItem -LiteralPath $root -Filter "Azure.CodeSigning.Dlib.dll" -Recurse -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match '\\x64\\Azure\.CodeSigning\.Dlib\.dll$' } |
                Sort-Object FullName -Descending |
                Select-Object -First 1
            if ($found) {
                return $found.FullName
            }
        }
    }
    return $null
}

function Assert-AuthenticodeValid([string[]]$TargetPaths) {
    # Pin Security module to $PSHOME so pwsh->powershell.exe PSModulePath inheritance cannot load an incompatible DLL.
    if (-not (Get-Module -Name "Microsoft.PowerShell.Security")) {
        $secModule = Join-Path $PSHOME "Modules\Microsoft.PowerShell.Security\Microsoft.PowerShell.Security.psd1"
        if (Test-Path -LiteralPath $secModule -PathType Leaf) {
            Import-Module -Name $secModule -ErrorAction Stop
        }
    }
    $failures = New-Object System.Collections.Generic.List[string]
    foreach ($file in $TargetPaths) {
        $leaf = Split-Path -Leaf $file
        $sig = Get-AuthenticodeSignature -LiteralPath $file
        if ($sig.Status -ne "Valid") {
            $failures.Add("${leaf}: Authenticode status is '$($sig.Status)' ($($sig.StatusMessage))")
            continue
        }
        if ($null -eq $sig.TimeStamperCertificate) {
            $failures.Add("${leaf}: Missing RFC 3161 TimeStamperCertificate")
            continue
        }
        Write-Host "[VERIFIED] $leaf (Valid Authenticode + RFC 3161 timestamp)"
    }
    if ($failures.Count -gt 0) {
        throw ("Authenticode verification failed:`n - " + ($failures -join "`n - "))
    }
}

function Invoke-AzureTrustedSigning([string[]]$TargetPaths, [string]$TsUrl) {
    $endpoint = $env:AZURE_SIGNING_ENDPOINT
    $account = $env:AZURE_SIGNING_ACCOUNT
    $profile = $env:AZURE_SIGNING_PROFILE
    $dlib = Find-AzureSigningDlib
    if ($dlib) {
        $signtool = Find-SignTool
        $metaPath = Join-Path ([System.IO.Path]::GetTempPath()) ("fuse-ats-" + [guid]::NewGuid().ToString("N") + ".json")
        $metaJson = @{
            Endpoint               = $endpoint
            CodeSigningAccountName = $account
            CertificateProfileName = $profile
        } | ConvertTo-Json -Compress
        try {
            [System.IO.File]::WriteAllText($metaPath, $metaJson, (New-Object System.Text.UTF8Encoding($false)))
            foreach ($file in $TargetPaths) {
                $leaf = Split-Path -Leaf $file
                Write-Host "[SIGN] Azure Trusted Signing (signtool) -> $leaf"
                & $signtool sign /fd SHA256 /tr $TsUrl /td SHA256 /dlib $dlib /dmdf $metaPath $file
                if ($LASTEXITCODE -ne 0) {
                    throw "signtool.exe failed with exit code $LASTEXITCODE while signing $leaf"
                }
            }
        } finally {
            if (Test-Path -LiteralPath $metaPath -PathType Leaf) {
                Remove-Item -LiteralPath $metaPath -Force -ErrorAction SilentlyContinue
            }
        }
        return
    }
    $tsCmd = Get-Command "Invoke-TrustedSigning" -ErrorAction SilentlyContinue
    if ($tsCmd) {
        Write-Host "[SIGN] Azure Trusted Signing (TrustedSigning module) -> $($TargetPaths.Count) file(s)"
        Invoke-TrustedSigning `
            -Endpoint $endpoint `
            -CodeSigningAccountName $account `
            -CertificateProfileName $profile `
            -TimestampRfc3161 $TsUrl `
            -TimestampDigest "SHA256" `
            -FileDigest "SHA256" `
            -Files $TargetPaths
        return
    }
    throw "Azure Trusted Signing credentials are set, but neither Azure.CodeSigning.Dlib.dll nor Invoke-TrustedSigning was found."
}

function Invoke-PfxOrThumbprintSigning([string[]]$TargetPaths, [string]$TsUrl) {
    $pfxPath = $env:FUSE_SIGNING_PFX_PATH
    $thumbprint = $env:FUSE_SIGNING_CERT_THUMBPRINT
    if (-not [string]::IsNullOrWhiteSpace($pfxPath)) {
        if (-not (Test-Path -LiteralPath $pfxPath -PathType Leaf)) {
            throw "FUSE_SIGNING_PFX_PATH does not point to an existing file."
        }
        $signtool = Find-SignTool
        $resolvedPfx = (Resolve-Path -LiteralPath $pfxPath).Path
        $importParams = @{
            FilePath          = $resolvedPfx
            CertStoreLocation = "Cert:\CurrentUser\My"
        }
        if (-not [string]::IsNullOrWhiteSpace($env:FUSE_SIGNING_PFX_PASSWORD)) {
            $importParams["Password"] = ConvertTo-SecureString -String $env:FUSE_SIGNING_PFX_PASSWORD -AsPlainText -Force
        }
        $preExisting = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
        foreach ($existing in (Get-ChildItem -Path "Cert:\CurrentUser\My" -ErrorAction SilentlyContinue)) {
            [void]$preExisting.Add([string]$existing.Thumbprint)
        }
        $importedCerts = @()
        try {
            $importedCerts = @(Import-PfxCertificate @importParams)
            $signingCert = $importedCerts | Where-Object { $_.HasPrivateKey } | Select-Object -First 1
            if (-not $signingCert) {
                $signingCert = $importedCerts | Select-Object -First 1
            }
            $importedThumb = if ($signingCert) { [string]$signingCert.Thumbprint } else { "" }
            if ($importedThumb -notmatch '^[0-9a-fA-F]{40,64}$') {
                throw "Imported PFX certificate did not return a valid thumbprint."
            }
            foreach ($file in $TargetPaths) {
                $leaf = Split-Path -Leaf $file
                Write-Host "[SIGN] PFX Authenticode (transient Cert:\CurrentUser\My /sha1) -> $leaf"
                $signArgs = @("sign", "/fd", "SHA256", "/tr", $TsUrl, "/td", "SHA256", "/s", "My", "/sha1", $importedThumb, $file)
                & $signtool @signArgs
                if ($LASTEXITCODE -ne 0) {
                    throw "signtool.exe failed with exit code $LASTEXITCODE while signing $leaf"
                }
            }
        } finally {
            foreach ($cert in $importedCerts) {
                $thumb = [string]$cert.Thumbprint
                if (-not [string]::IsNullOrWhiteSpace($thumb) -and -not $preExisting.Contains($thumb)) {
                    $certItemPath = "Cert:\CurrentUser\My\$thumb"
                    if (Test-Path -LiteralPath $certItemPath) {
                        Remove-Item -LiteralPath $certItemPath -Force -ErrorAction SilentlyContinue
                    }
                }
            }
        }
        return
    }
    if ($thumbprint -notmatch '^[0-9a-fA-F]{40,64}$') {
        throw "FUSE_SIGNING_CERT_THUMBPRINT must be a valid 40-64 character hex digest."
    }
    if (-not [string]::IsNullOrWhiteSpace($env:FUSE_SIGNING_CERT_STORE)) {
        if ($env:FUSE_SIGNING_CERT_STORE -notmatch '^[A-Za-z0-9_\\.-]{1,64}$') {
            throw "Invalid FUSE_SIGNING_CERT_STORE: must match ^[A-Za-z0-9_\\.-]{1,64}$."
        }
    }
    $signtool = Find-SignTool
    foreach ($file in $TargetPaths) {
        $leaf = Split-Path -Leaf $file
        Write-Host "[SIGN] Certificate store Authenticode (signtool) -> $leaf"
        $signArgs = New-Object System.Collections.Generic.List[string]
        $signArgs.AddRange([string[]]@("sign", "/fd", "SHA256", "/tr", $TsUrl, "/td", "SHA256", "/sha1", $thumbprint))
        if ($env:FUSE_SIGNING_MACHINE_STORE -eq "1") {
            $signArgs.Add("/sm")
        }
        if (-not [string]::IsNullOrWhiteSpace($env:FUSE_SIGNING_CERT_STORE)) {
            $signArgs.Add("/s")
            $signArgs.Add($env:FUSE_SIGNING_CERT_STORE)
        }
        $signArgs.Add($file)
        & $signtool @($signArgs.ToArray())
        if ($LASTEXITCODE -ne 0) {
            throw "signtool.exe failed with exit code $LASTEXITCODE while signing $leaf"
        }
    }
}

try {
    if ($TimestampUrl -notmatch '^https?://[^\s"]+$') {
        throw "Invalid TimestampUrl '$TimestampUrl': must be an http:// or https:// URL."
    }
    [string[]]$resolvedPaths = @(Resolve-TargetPaths -InputPaths $Paths)

    if ($VerifyOnly) {
        Assert-AuthenticodeValid -TargetPaths $resolvedPaths
        exit 0
    }

    $azureVars = @("AZURE_SIGNING_ENDPOINT", "AZURE_SIGNING_ACCOUNT", "AZURE_SIGNING_PROFILE")
    $setAzure = @($azureVars | Where-Object { -not [string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($_)) })
    if ($setAzure.Count -gt 0 -and $setAzure.Count -lt $azureVars.Count) {
        $missing = @($azureVars | Where-Object { [string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($_)) })
        throw "Incomplete Azure Trusted Signing configuration; missing: $($missing -join ', ')"
    }
    $hasAzure = ($setAzure.Count -eq $azureVars.Count)
    $hasPfxOrThumb = (-not [string]::IsNullOrWhiteSpace($env:FUSE_SIGNING_PFX_PATH)) -or (-not [string]::IsNullOrWhiteSpace($env:FUSE_SIGNING_CERT_THUMBPRINT))

    if ($hasAzure) {
        Invoke-AzureTrustedSigning -TargetPaths $resolvedPaths -TsUrl $TimestampUrl
        Assert-AuthenticodeValid -TargetPaths $resolvedPaths
        exit 0
    }

    if ($hasPfxOrThumb) {
        Invoke-PfxOrThumbprintSigning -TargetPaths $resolvedPaths -TsUrl $TimestampUrl
        Assert-AuthenticodeValid -TargetPaths $resolvedPaths
        exit 0
    }

    if ($RequireSignature) {
        Write-Host "[VERIFY] No signing credentials configured and -RequireSignature is set; verifying existing signatures."
        Assert-AuthenticodeValid -TargetPaths $resolvedPaths
        exit 0
    }

    $names = @($resolvedPaths | ForEach-Object { Split-Path -Leaf $_ }) -join ", "
    Write-Host "[DRY-RUN] No Authenticode signing credentials configured; skipping signing for $($resolvedPaths.Count) file(s): $names"
    exit 0
} catch {
    [Console]::Error.WriteLine("ERROR: $($_.Exception.Message)")
    exit 1
}
