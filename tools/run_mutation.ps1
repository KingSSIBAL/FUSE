# FUSE Python Mutation Testing Runner (Cosmic Ray + cr_filter_annotations.py)
[CmdletBinding()]
param(
    [string]$Modules = $(if ($null -ne $env:modules) { $env:modules } else { "comparisons,blocking,normalize,cluster,review,splink_layer" }),
    [string]$Test = $(if ($null -ne $env:test) { $env:test } else { "" }),
    [string]$Workers = $(if ($null -ne $env:workers) { $env:workers } else { "4" }),
    [string]$Diff = $(if ($null -ne $env:diff) { $env:diff } else { "" }),
    [string]$Shard = $(if ($null -ne $env:shard) { $env:shard } else { "" }),
    [switch]$DumpModuleMap = $false
)
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false

$script:IsWin = if (Test-Path Variable:IsWindows) { [bool]$IsWindows } else { $true }

function Invoke-NativeAllowStderr([scriptblock]$Command) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Command } finally { $ErrorActionPreference = $prev }
}

function Get-JunitGlobalTimeout([string]$JunitPath, [double]$WallFallbackSec) {
    $serialSum = 0.0
    $maxSingle = 0.0
    $tcCount = 0
    if (-not [string]::IsNullOrWhiteSpace($JunitPath) -and (Test-Path -LiteralPath $JunitPath -PathType Leaf)) {
        try {
            [xml]$doc = Get-Content -LiteralPath $JunitPath -Raw
            foreach ($tc in $doc.SelectNodes("//testcase")) {
                $val = 0.0
                if ([double]::TryParse($tc.GetAttribute("time"), [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$val) -and -not [double]::IsNaN($val) -and -not [double]::IsInfinity($val) -and $val -ge 0.0) {
                    $serialSum += $val
                    if ($val -gt $maxSingle) { $maxSingle = $val }
                    $tcCount++
                }
            }
        } catch {}
    }
    if ($tcCount -eq 0) {
        return [Math]::Max(15.0, [Math]::Round(5.0 * $WallFallbackSec + 15.0, 1))
    }
    $cap = [Math]::Max(300.0, 5.0 * $maxSingle + 15.0)
    return [Math]::Max(15.0, [Math]::Round([Math]::Min($cap, 5.0 * $serialSum + 15.0), 1))
}

function Stop-ProcessTree([System.Diagnostics.Process]$Proc) {
    try {
        if (-not $Proc.HasExited) {
            if ($script:IsWin) {
                Invoke-NativeAllowStderr { & taskkill /PID $Proc.Id /T /F *>$null }
            } else {
                $Proc.Kill($true)
            }
            $null = $Proc.WaitForExit(2000)
        }
    } catch {} finally {
        $Proc.Dispose()
    }
}

# Compact domain/override test mapping; all module keys are derived dynamically from engine/src/fused_engine/.
$domainTestMap = @{
    "comparisons"             = "tests/unit/test_matching_rules.py tests/unit/test_comparisons.py"
    "blocking"                = "tests/unit/test_blocking_rules.py tests/unit/test_blocking_skew_and_cache.py tests/unit/test_blocking_metablocking.py tests/unit/test_metablocking_oasis_api.py"
    "cluster"                 = "tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_correlation.py tests/unit/test_correlation_remediation.py tests/unit/test_cluster_ktruss_confidence.py tests/unit/test_cluster_metrics.py tests/unit/test_cluster_runner_metrics_remediation.py tests/unit/test_cluster_truth_resolution.py tests/unit/test_cluster_incremental.py tests/unit/test_incremental_drift_online_em.py tests/unit/test_cluster_runner.py tests/unit/test_cluster_hairball_types.py tests/unit/test_cluster_sbl.py"
    "cluster/correlation"     = "tests/unit/test_cluster_correlation.py tests/unit/test_correlation_remediation.py tests/unit/test_cluster_ktruss_confidence.py"
    "cluster/correlation/constraints" = "tests/unit/test_cluster_correlation.py tests/unit/test_correlation_remediation.py"
    "cluster/correlation/topology" = "tests/unit/test_cluster_ktruss_confidence.py tests/unit/test_correlation_remediation.py"
    "cluster/incremental"     = "tests/unit/test_cluster_incremental.py tests/unit/test_cluster_active_nodes.py tests/unit/test_incremental_drift_online_em.py tests/integration/test_wave3_incremental_topology.py"
    "cluster/incremental_drift" = "tests/unit/test_incremental_drift_online_em.py"
    "cluster/incremental_persist/telemetry" = "tests/unit/test_incremental_drift_online_em.py tests/unit/test_cluster_incremental.py"
    "cluster/metrics"         = "tests/unit/test_cluster_metrics.py tests/unit/test_cluster_runner_metrics_remediation.py tests/unit/test_cluster_truth_resolution.py tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_hairball_types.py tests/unit/test_cluster_runner.py tests/unit/test_dashboard_metrics.py"
    "cluster/persist"         = "tests/unit/test_cluster_runner.py tests/unit/test_cluster_incremental.py tests/unit/api/test_outputs.py"
    "cluster/runner"          = "tests/unit/test_cluster_runner.py tests/unit/test_cluster_runner_metrics_remediation.py tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_correlation.py tests/unit/test_cluster_sbl.py tests/integration/test_wave3_stack_c_wiring.py"
    "review"                  = "tests/unit/test_review_queue.py tests/unit/test_review_labels.py tests/unit/test_review_holdout.py tests/unit/test_holdout_oasis_sampling.py tests/unit/test_review_slt.py tests/unit/test_review_active_cleanlab.py tests/unit/test_calibration_ltt.py"
    "review/calibration"      = "tests/unit/test_review_active_cleanlab.py tests/unit/test_calibration_ltt.py"
    "review/oasis"            = "tests/unit/test_review_active_cleanlab.py tests/unit/test_holdout_oasis_sampling.py tests/unit/test_metablocking_oasis_api.py"
    "review/holdout"          = "tests/unit/test_review_holdout.py tests/unit/test_holdout_oasis_sampling.py tests/unit/api/test_review.py"
    "review/sampling"         = "tests/unit/test_review_queue.py tests/unit/test_holdout_oasis_sampling.py tests/unit/test_review_active_cleanlab.py"
    "splink_layer"            = "tests/unit/test_splink_settings.py tests/unit/test_splink_training.py tests/unit/test_splink_slt.py tests/unit/test_splink_predict_tf.py tests/unit/test_cluster_sbl.py tests/unit/test_sbl_remediation.py tests/unit/test_evaluation_truth_ht.py"
    "splink_layer/charts"     = "tests/unit/test_splink_training.py tests/unit/api/test_charts.py"
    "splink_layer/cluster"    = "tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_metrics.py tests/unit/test_cluster_hairball_types.py tests/unit/test_cluster_sbl.py tests/unit/test_sbl_remediation.py"
    "splink_layer/predict"    = "tests/unit/test_splink_predict_tf.py tests/unit/test_predict_blocking.py tests/unit/test_predict_scoring.py tests/unit/test_splink_and_hygiene.py"
    "splink_layer/settings"   = "tests/unit/test_splink_settings.py tests/unit/test_matching_rules.py tests/unit/test_comparisons.py tests/unit/test_blocking_rules.py"
    "splink_layer/slt_scoring"= "tests/unit/test_splink_slt.py tests/unit/test_review_slt.py"
    "splink_layer/tf"         = "tests/unit/test_splink_predict_tf.py"
    "splink_layer/_compat"    = "tests/unit/test_splink_and_hygiene.py tests/unit/test_splink_settings.py tests/unit/test_splink_slt.py tests/unit/test_splink_training.py tests/unit/test_cluster_metrics.py"
    "training"                = "tests/unit/test_training.py tests/unit/test_training_retrain.py tests/integration/test_wave3_stack_c_wiring.py"
    "predict"                 = "tests/unit/test_predict_blocking.py tests/unit/test_predict_scoring.py tests/unit/test_predict_runner.py tests/integration/test_wave3_stack_c_wiring.py"
    "export"                  = "tests/unit/test_ingest_and_export.py tests/unit/test_export_fd_survivorship_mi.py tests/unit/test_export_mi_fd_remediation.py tests/unit/test_export_security.py"
    "export/imputation"       = "tests/unit/test_export_fd_survivorship_mi.py tests/unit/test_export_mi_fd_remediation.py"
    "export/survivorship_rules" = "tests/unit/test_export_fd_survivorship_mi.py tests/unit/test_export_mi_fd_remediation.py"
    "ingest"                  = "tests/unit/test_ingest_and_export.py tests/unit/api/test_ingest.py"
    "normalize"               = "tests/unit/test_normalize.py tests/unit/test_normalize_rare_token_idf.py tests/unit/test_org_simhash_s2br.py"
    "normalize/org_signature" = "tests/unit/test_org_simhash_s2br.py"
    "normalize/rare_tokens"   = "tests/unit/test_normalize_rare_token_idf.py"
    "normalize/dba"           = "tests/unit/test_normalize.py"
    "profile"                 = "tests/unit/test_profile.py tests/unit/test_seed_reproducibility.py"
    "sqlutil"                 = "tests/unit/test_sqlutil.py tests/unit/test_sbl_remediation.py tests/unit/test_core_runtime.py"
    "governor"                = "tests/unit/test_core_runtime.py tests/unit/test_governor_and_schemas.py"
    "storage"                 = "tests/unit/test_storage.py tests/unit/test_storage_hydration.py tests/unit/test_storage_resilience.py"
    "storage/database"        = "tests/unit/test_storage.py tests/unit/test_api_deps_and_unicode.py tests/unit/test_storage_resilience.py tests/unit/test_sqlutil.py"
    "storage/udfs"            = "tests/unit/test_storage.py tests/unit/test_normalize.py tests/unit/test_storage_hydration.py"
    "jobs"                    = "tests/unit/test_jobs.py tests/unit/test_jobs_lifecycle.py tests/unit/test_jobs_recovery.py tests/unit/test_observability.py"
    "libraries"               = "tests/unit/test_libraries.py tests/unit/api/test_normalize_and_libraries.py"
    "app"                     = "tests/unit/test_core_runtime.py tests/unit/test_guards_and_schemas.py tests/unit/test_api_deps_and_unicode.py tests/unit/test_splink_and_hygiene.py"
    "cache"                   = "tests/unit/test_observability.py"
    "errors"                  = "tests/unit/test_guards_and_schemas.py tests/unit/test_splink_and_hygiene.py"
    "logging"                 = "tests/unit/test_core_runtime.py tests/unit/test_observability.py"
    "presets"                 = "tests/unit/test_ph_seed_and_presets.py tests/unit/test_ingest_and_export.py tests/unit/test_matching_rules.py tests/unit/api/test_projects.py"
    "api/deps"                = "tests/unit/test_api_deps_and_unicode.py tests/unit/test_core_runtime.py tests/unit/test_guards_and_schemas.py tests/unit/api/test_projects.py"
    "api/export_openapi"      = "tests/unit/test_core_runtime.py tests/unit/test_guards_and_schemas.py"
    "api/responses"           = "tests/unit/test_guards_and_schemas.py tests/unit/test_splink_and_hygiene.py"
    "api/routers/blocking"    = "tests/unit/api/test_blocking_and_comparisons.py tests/unit/test_metablocking_oasis_api.py"
    "api/routers/comparisons" = "tests/unit/api/test_blocking_and_comparisons.py tests/unit/test_comparisons.py"
    "api/routers/dashboard"   = "tests/unit/test_dashboard_metrics.py tests/unit/test_survey_ci.py tests/unit/test_review_holdout.py tests/unit/test_holdout_oasis_sampling.py tests/unit/test_metablocking_oasis_api.py tests/unit/api/test_dashboard.py"
    "api/routers/dashboard_stats/survey_ci" = "tests/unit/test_dashboard_metrics.py tests/unit/test_survey_ci.py tests/unit/test_review_holdout.py"
    "api/routers/libraries"   = "tests/unit/api/test_normalize_and_libraries.py"
    "api/routers/normalize"   = "tests/unit/api/test_normalize_and_libraries.py"
    "api/routers/outputs"     = "tests/unit/api/test_outputs.py tests/unit/test_export_security.py tests/unit/test_outputs_clusters_topology_guard.py"
    "api/routers/predict"     = "tests/unit/api/test_predict.py tests/integration/test_wave3_stack_c_wiring.py"
    "api/routers/review"      = "tests/unit/api/test_review.py tests/unit/api/test_review_labels.py tests/unit/test_review_labels.py tests/unit/test_review_queue.py tests/unit/test_review_holdout.py tests/unit/test_holdout_oasis_sampling.py tests/unit/test_review_slt.py tests/unit/test_calibration_ltt.py tests/integration/test_wave3_oasis_live.py"
    "api/routers/review_rounds"  = "tests/unit/api/test_review.py tests/unit/test_holdout_oasis_sampling.py tests/unit/test_review_queue.py tests/unit/test_review_holdout.py tests/unit/api/test_review_labels.py tests/unit/test_review_labels.py tests/integration/test_wave3_oasis_live.py"
    "api/routers/review_tickets" = "tests/unit/api/test_review.py tests/unit/test_review_queue.py tests/unit/test_review_slt.py tests/unit/test_review_holdout.py tests/unit/api/test_review_labels.py"
    "api/routers/system"      = "tests/unit/api/test_system.py tests/unit/test_observability.py tests/unit/test_jobs.py tests/unit/test_core_runtime.py"
    "schemas"                 = "tests/unit/test_guards_and_schemas.py"
}

function Resolve-DynamicModuleMap([string]$RepoRoot) {
    $srcRoot = Join-Path $RepoRoot "engine/src/fused_engine"
    $engRoot = Join-Path $RepoRoot "engine"
    $mods = [System.Collections.Generic.SortedSet[string]]::new([System.StringComparer]::Ordinal)
    foreach ($dir in Get-ChildItem -LiteralPath $srcRoot -Directory -Recurse) {
        if ($dir.Name -eq "__pycache__") { continue }
        $rel = $dir.FullName.Substring($srcRoot.Length + 1).Replace('\', '/')
        if ($rel -in @("api", "api/routers")) { continue }
        [void]$mods.Add($rel)
    }
    foreach ($file in Get-ChildItem -LiteralPath $srcRoot -Filter "*.py" -File -Recurse) {
        if ($file.Name -in @("__init__.py", "__main__.py")) { continue }
        $rel = $file.FullName.Substring($srcRoot.Length + 1).Replace('\', '/') -replace '\.py$', ''
        [void]$mods.Add($rel)
    }
    $resolved = [ordered]@{}
    foreach ($m in $mods) {
        if ($domainTestMap.ContainsKey($m)) {
            $resolved[$m] = $domainTestMap[$m]
            continue
        }
        $candidate = $null
        if ($m -like "cluster/incremental*") {
            $candidate = $domainTestMap["cluster/incremental"]
        } elseif ($m -eq "splink_layer/evaluation" -or $m -like "splink_layer/evaluation/*") {
            $candidate = "tests/unit/test_evaluation_truth_ht.py tests/unit/test_review_holdout.py tests/unit/test_dashboard_metrics.py tests/unit/test_splink_training.py"
        } elseif ($m -in @("splink_layer/em", "splink_layer/training", "splink_layer/type_align") -or $m -like "splink_layer/em/*") {
            $candidate = "tests/unit/test_splink_training.py tests/unit/test_training.py tests/unit/test_training_retrain.py tests/unit/test_property_invariants.py tests/unit/test_bayes_factor_monotonicity.py"
        } elseif ($m -like "api/routers/*") {
            $leaf = $m.Substring("api/routers/".Length)
            $rootPrefix = $leaf.Split('/')[0].Split('_')[0]
            $routerKey = "api/routers/$rootPrefix"
            if ($domainTestMap.ContainsKey($routerKey)) {
                $candidate = $domainTestMap[$routerKey]
            } else {
                $apiTest = "tests/unit/api/test_$rootPrefix.py"
                if (Test-Path -LiteralPath (Join-Path $engRoot $apiTest) -PathType Leaf) {
                    $candidate = $apiTest
                }
            }
        }
        if (-not $candidate) {
            $parts = $m.Split('/')
            $topPkg = $parts[0]
            $parentPkg = if ($parts.Count -ge 2) { "$($parts[0])/$($parts[1])" } else { $topPkg }
            $directTest = "tests/unit/test_$($m -replace '/', '_').py"
            if (Test-Path -LiteralPath (Join-Path $engRoot $directTest) -PathType Leaf) {
                $candidate = $directTest
            } elseif ($domainTestMap.ContainsKey($parentPkg)) {
                $candidate = $domainTestMap[$parentPkg]
            } elseif ($domainTestMap.ContainsKey($topPkg)) {
                $candidate = $domainTestMap[$topPkg]
            } else {
                $candidate = "tests/unit"
            }
        }
        $resolved[$m] = $candidate
    }
    return $resolved
}

function Start-HttpWorkerWithRetry(
    [string]$CrExe,
    [string]$WorkDir,
    [string]$EngineDir,
    [string]$ResourcesDir,
    [System.Collections.Generic.HashSet[int]]$UsedPorts,
    [int]$MaxAttempts = 3
) {
    $lastReason = "unknown"
    $pathSep = [System.IO.Path]::PathSeparator
    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        $port = 0
        for ($pTry = 0; $pTry -lt 10; $pTry++) {
            $l = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
            $l.Start()
            $cand = ([System.Net.IPEndPoint]$l.LocalEndpoint).Port
            $l.Stop()
            if ($UsedPorts.Add($cand)) { $port = $cand; break }
        }
        if ($port -eq 0) { throw "Failed to allocate unique ephemeral port for cosmic-ray http-worker" }

        $psi = [System.Diagnostics.ProcessStartInfo]::new($CrExe, "http-worker --port $port")
        $psi.WorkingDirectory = $WorkDir
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        # Keep mutated WorkDir/src first while exposing engine/tests for tests.conftest; allow .venv .pyc reuse (cosmic-ray sets PYTHONDONTWRITEBYTECODE=1 only on mutated child pytest runs).
        $psi.Environment["PYTHONPATH"] = ((Join-Path $WorkDir "src") + $pathSep + $EngineDir)
        $psi.Environment["PYTHONUTF8"] = "1"
        $psi.Environment["HYPOTHESIS_PROFILE"] = "mutate"
        $psi.Environment["FUSE_MUTATION_DUCKDB_THREADS"] = "1"
        $psi.Environment["OMP_NUM_THREADS"] = "1"
        $psi.Environment["OPENBLAS_NUM_THREADS"] = "1"
        $psi.Environment["FUSE_RESOURCES_DIR"] = $ResourcesDir
        $proc = [System.Diagnostics.Process]::Start($psi)

        $ready = $false
        $exitedEarly = $false
        for ($t = 0; $t -lt 300; $t++) {
            if ($proc.HasExited) {
                $exitedEarly = $true
                $lastReason = "cosmic-ray http-worker exited early on port $port (code $($proc.ExitCode), attempt $attempt/$MaxAttempts)"
                break
            }
            $c = [System.Net.Sockets.TcpClient]::new()
            try {
                $c.Connect([System.Net.IPAddress]::Loopback, $port)
                $ready = $true
                break
            } catch {} finally {
                $c.Dispose()
            }
            Start-Sleep -Milliseconds 50
        }
        if ($ready) {
            return [PSCustomObject]@{ Process = $proc; Port = $port }
        }
        Stop-ProcessTree -Proc $proc
        if (-not $exitedEarly) {
            $lastReason = "Timed out waiting for cosmic-ray http-worker on port $port (attempt $attempt/$MaxAttempts)"
        }
    }
    throw $lastReason
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$modMap = Resolve-DynamicModuleMap -RepoRoot $repoRoot

if ($DumpModuleMap) {
    $modMap | ConvertTo-Json -Depth 3
    exit 0
}

$rawMods = $Modules
$rawTest = $Test
$rawDiff = $Diff
$rawShard = $Shard
$wCount = 0

if ([string]::IsNullOrWhiteSpace($rawMods)) {
    [Console]::Error.WriteLine("No modules provided")
    exit 1
}
if (-not [int]::TryParse($Workers, [ref]$wCount) -or $wCount -lt 1 -or $wCount -gt 16) {
    [Console]::Error.WriteLine("Invalid workers count (must be 1..16): $Workers")
    exit 1
}
if (-not [string]::IsNullOrWhiteSpace($rawShard)) {
    if ($rawShard -cnotmatch '^[0-9]+/[0-9]+$') {
        [Console]::Error.WriteLine("Invalid shard spec (expected K/N): $rawShard")
        exit 1
    }
    $sp = $rawShard.Split('/')
    if ([int]$sp[1] -lt 1 -or [int]$sp[0] -ge [int]$sp[1]) {
        [Console]::Error.WriteLine("Shard out of range (need 0 <= K < N, N >= 1): $rawShard")
        exit 1
    }
}

$tmpDiff = $null
$diffFileArg = $null
$prevHyp = $env:HYPOTHESIS_PROFILE
$hadHyp = Test-Path Env:HYPOTHESIS_PROFILE
$prevCov = $env:COVERAGE_FILE
$hadCov = Test-Path Env:COVERAGE_FILE
$tempRoot = [System.IO.Path]::GetTempPath()
$jobId = [guid]::NewGuid().ToString("N").Substring(0, 8)
$sharedProcs = [System.Collections.Generic.List[System.Diagnostics.Process]]::new()
$sharedWDirs = [System.Collections.Generic.List[string]]::new()
$sharedWorkerUrls = [System.Collections.Generic.List[string]]::new()
$covPrepassCache = @{}
$covCacheDirs = [System.Collections.Generic.List[string]]::new()
$workersStarted = $false
$useForkExecutor = (-not $script:IsWin) -and ($env:FUSE_MUTATION_EXECUTOR -ne "http")
$cacheDir = if (-not [string]::IsNullOrWhiteSpace($env:FUSE_MUTATION_CACHE_DIR)) { $env:FUSE_MUTATION_CACHE_DIR } else { "" }
$killHistoryDir = if (-not [string]::IsNullOrWhiteSpace($cacheDir)) { $cacheDir } else { Join-Path ([System.Environment]::GetFolderPath("UserProfile")) ".cache/fuse-mutation" }
$killHistoryPath = Join-Path $killHistoryDir "kill-history.json"

Push-Location $repoRoot
try {
    $env:HYPOTHESIS_PROFILE = "mutate"
    $engineDir = (Resolve-Path "engine").Path
    $venvBin = if ($script:IsWin) { "engine/.venv/Scripts" } else { "engine/.venv/bin" }
    $venvPyRel = if ($script:IsWin) { ".venv/Scripts/python.exe" } else { ".venv/bin/python" }
    $venvPyPath = if ($script:IsWin) { "$venvBin/python.exe" } else { "$venvBin/python" }
    $crExePath = if ($script:IsWin) { "$venvBin/cosmic-ray.exe" } else { "$venvBin/cosmic-ray" }

    if (-not [string]::IsNullOrWhiteSpace($rawDiff)) {
        if (-not $rawDiff.Contains('..') -and (Test-Path -LiteralPath $rawDiff -PathType Leaf)) {
            $diffFileArg = (Resolve-Path -LiteralPath $rawDiff).Path
        } else {
            if ($rawDiff -cnotmatch '^[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*(?:\.\.\.?[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*)?$') {
                [Console]::Error.WriteLine("Invalid diff ref or path: $rawDiff")
                exit 1
            }
            $tmpDiff = Join-Path $tempRoot ("cr-diff-" + [guid]::NewGuid().ToString("N").Substring(0, 8) + ".diff")
            $diffLines = Invoke-NativeAllowStderr { & git diff -U0 $rawDiff }
            if ($LASTEXITCODE -ne 0) {
                [Console]::Error.WriteLine("git diff failed for ref: $rawDiff")
                exit 1
            }
            [System.IO.File]::WriteAllLines($tmpDiff, @($diffLines), [System.Text.UTF8Encoding]::new($false))
            $diffFileArg = $tmpDiff
        }
    }

    foreach ($entry in $rawMods.Split(',')) {
        $rawMod = $entry.Trim()
        if ([string]::IsNullOrWhiteSpace($rawMod) -or $rawMod -cnotmatch '^[A-Za-z0-9_./-]+$' -or $rawMod.Contains('..') -or $rawMod.StartsWith('/')) {
            [Console]::Error.WriteLine("Invalid module path: $rawMod")
            exit 1
        }
        $mod = $rawMod -replace '\.py$', ''
        if (Test-Path "engine/src/fused_engine/$mod" -PathType Container) {
            $modPath = "src/fused_engine/$mod"
        } elseif (Test-Path "engine/src/fused_engine/$mod.py" -PathType Leaf) {
            $modPath = "src/fused_engine/$mod.py"
        } else {
            [Console]::Error.WriteLine("Module not found: $mod")
            exit 1
        }

        if (-not [string]::IsNullOrWhiteSpace($rawTest)) {
            foreach ($tok in $rawTest.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries)) {
                if ($tok -cnotmatch '^[A-Za-z0-9_./-]+$' -or $tok.Contains('..') -or $tok.StartsWith('/') -or -not (Test-Path "engine/$tok")) {
                    [Console]::Error.WriteLine("Invalid or missing test path: $tok")
                    exit 1
                }
            }
            $testArg = $rawTest
        } elseif ($modMap.Contains($mod)) {
            $testArg = $modMap[$mod]
        } else {
            $testArg = "tests/unit"
        }
        $testTokens = @($testArg.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries))

        $cacheMarker = $null
        if (-not [string]::IsNullOrWhiteSpace($cacheDir)) {
            $hashArgs = @("../tools/cr_cov_select.py", "hash", "--repo-root", $repoRoot, "--module", $modPath, "--tests") + $testTokens
            if ($diffFileArg) { $hashArgs += @("--diff-file", $diffFileArg) }
            if (-not [string]::IsNullOrWhiteSpace($rawShard)) { $hashArgs += @("--shard", $rawShard) }
            $modHash = (Invoke-NativeAllowStderr { & uv run --frozen --directory engine python @hashArgs } | Out-String).Trim()
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            $cacheMarker = Join-Path $cacheDir "$modHash.ok"
            if (Test-Path -LiteralPath $cacheMarker -PathType Leaf) {
                Write-Output "Cache hit for $modPath ($modHash); skipping mutation run."
                continue
            }
        }

        $id = [guid]::NewGuid().ToString("N").Substring(0, 8)
        $tmp = Join-Path $tempRoot "cr-$id"
        New-Item -ItemType Directory -Path $tmp -Force | Out-Null
        try {
            $cfg = Join-Path $tmp "cr.toml"
            $db = Join-Path $tmp "cr.sqlite"
            $localLines = @(
                "[cosmic-ray]",
                "module-path = `"$modPath`"",
                "timeout = 60.0",
                "excluded-modules = []",
                "test-command = `"$venvPyRel -m pytest -o addopts= --import-mode=importlib -p no:cov -p no:cacheprovider $testArg -x -q --tb=no`"",
                "",
                "[cosmic-ray.distributor]",
                'name = "local"'
            )
            [System.IO.File]::WriteAllLines($cfg, $localLines, [System.Text.UTF8Encoding]::new($false))
            Invoke-NativeAllowStderr { & uv run --frozen --directory engine cosmic-ray init $cfg $db }
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

            $filterArgs = @("../tools/cr_filter_annotations.py", $db)
            if ($diffFileArg) { $filterArgs += @("--diff-file", $diffFileArg, "--repo-root", $repoRoot) }
            if (-not [string]::IsNullOrWhiteSpace($rawShard)) { $filterArgs += @("--shard", $rawShard) }
            Invoke-NativeAllowStderr { & uv run --frozen --directory engine python @filterArgs }
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

            $remRaw = Invoke-NativeAllowStderr { & uv run --frozen --directory engine python -c "import sqlite3, sys; con = sqlite3.connect(sys.argv[1]); print(con.execute('SELECT COUNT(*) FROM work_items').fetchone()[0]); con.close()" $db }
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

            if ([int]("$remRaw" | Out-String).Trim() -eq 0) {
                Write-Output "No mutants remaining for $modPath after filtering; skipping exec and cr-rate."
            } else {
                $uniqueTestTokens = @($testTokens | Sort-Object -Unique)
                $prepassKey = $uniqueTestTokens -join ' '
                if ($covPrepassCache.ContainsKey($prepassKey)) {
                    $cachedPrepass = $covPrepassCache[$prepassKey]
                    $covFile = $cachedPrepass.CovFile
                    $junitXml = $cachedPrepass.JunitXml
                    $timeoutSec = $cachedPrepass.TimeoutSec
                    Write-Output "Reusing cached coverage pre-pass for $modPath (timeout=${timeoutSec}s)."
                } else {
                    $covDir = Join-Path $tempRoot ("cr-cov-$jobId-" + $covCacheDirs.Count)
                    New-Item -ItemType Directory -Path $covDir -Force | Out-Null
                    $covCacheDirs.Add($covDir)
                    $covFile = Join-Path $covDir ".coverage"
                    $junitXml = Join-Path $covDir "junit.xml"
                    $env:COVERAGE_FILE = $covFile
                    $prepassArgs = @("-m", "pytest", "-o", "addopts=", "--import-mode=importlib", "-p", "no:cacheprovider")
                    $savedThreadEnv = @{}
                    if ($wCount -gt 1) {
                        $prepassArgs += @("-n", "auto", "--maxprocesses=$wCount", "--dist=worksteal")
                        foreach ($k in @("FUSE_MUTATION_DUCKDB_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")) {
                            $savedThreadEnv[$k] = [System.Environment]::GetEnvironmentVariable($k, "Process")
                            if ([string]::IsNullOrWhiteSpace($savedThreadEnv[$k])) {
                                [System.Environment]::SetEnvironmentVariable($k, "1", "Process")
                            }
                        }
                    }
                    $prepassArgs += $uniqueTestTokens
                    $prepassArgs += @("--cov=fused_engine", "--cov-context=test", "--cov-fail-under=0", "--cov-report=", "--junitxml=$junitXml", "-q", "--tb=short")
                    $sw = [System.Diagnostics.Stopwatch]::StartNew()
                    try {
                        Invoke-NativeAllowStderr {
                            & uv run --frozen --directory engine python @prepassArgs
                        }
                    } finally {
                        foreach ($kv in $savedThreadEnv.GetEnumerator()) {
                            [System.Environment]::SetEnvironmentVariable($kv.Key, $kv.Value, "Process")
                        }
                    }
                    $sw.Stop()
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                    $timeoutSec = Get-JunitGlobalTimeout -JunitPath $junitXml -WallFallbackSec $sw.Elapsed.TotalSeconds
                    $covPrepassCache[$prepassKey] = @{
                        CovFile    = $covFile
                        JunitXml   = $junitXml
                        TimeoutSec = $timeoutSec
                    }
                }

                $venvPy = ((Resolve-Path $venvPyPath).Path -replace '\\', '/')
                if (-not $useForkExecutor -and $wCount -gt 1 -and -not $workersStarted) {
                    $crExe = (Resolve-Path $crExePath).Path
                    $usedPorts = [System.Collections.Generic.HashSet[int]]::new()
                    for ($i = 0; $i -lt $wCount; $i++) {
                        $wDir = Join-Path $tempRoot "cr-tmp-$jobId-w$i"
                        New-Item -ItemType Directory -Path $wDir -Force | Out-Null
                        $sharedWDirs.Add($wDir)
                        Copy-Item -LiteralPath "engine/src" -Destination (Join-Path $wDir "src") -Recurse -Force
                        Get-ChildItem -Path (Join-Path $wDir "src") -Directory -Filter "__pycache__" -Recurse | Remove-Item -Recurse -Force
                        Copy-Item -LiteralPath "engine/pyproject.toml" -Destination (Join-Path $wDir "pyproject.toml") -Force
                        $worker = Start-HttpWorkerWithRetry -CrExe $crExe -WorkDir $wDir -EngineDir $engineDir -ResourcesDir (Join-Path $repoRoot "resources") -UsedPorts $usedPorts
                        $sharedProcs.Add($worker.Process)
                        $sharedWorkerUrls.Add("http://127.0.0.1:$($worker.Port)")
                    }
                    $workersStarted = $true
                }

                $executorArg = if ($useForkExecutor) { "fork" } elseif ($sharedWorkerUrls.Count -gt 0) { "http" } else { "local" }
                $execArgs = @(
                    "../tools/cr_cov_select.py", "execute",
                    "--db", $db,
                    "--coverage", $covFile,
                    "--junit", $junitXml,
                    "--repo-root", $repoRoot,
                    "--python-exe", $venvPy,
                    "--timeout", "$timeoutSec",
                    "--executor", $executorArg,
                    "--workers", "$wCount",
                    "--kill-history", $killHistoryPath,
                    "--fallback-tests"
                ) + $testTokens
                if (-not $useForkExecutor) {
                    foreach ($u in $sharedWorkerUrls) { $execArgs += @("--worker-url", $u) }
                }
                Invoke-NativeAllowStderr { & uv run --frozen --directory engine python @execArgs }
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

                Invoke-NativeAllowStderr { & uv run --frozen --directory engine cr-report $db }
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                Invoke-NativeAllowStderr { & uv run --frozen --directory engine cr-rate --fail-over 10 $db }
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            }

            if ($cacheMarker) {
                New-Item -ItemType Directory -Path $cacheDir -Force | Out-Null
                [System.IO.File]::WriteAllText($cacheMarker, "$modPath`n", [System.Text.UTF8Encoding]::new($false))
            }
        } finally {
            Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
        }
    }
} finally {
    foreach ($p in $sharedProcs) { Stop-ProcessTree -Proc $p }
    foreach ($wd in $sharedWDirs) { Remove-Item -Recurse -Force $wd -ErrorAction SilentlyContinue }
    foreach ($cd in $covCacheDirs) { Remove-Item -Recurse -Force $cd -ErrorAction SilentlyContinue }
    Pop-Location
    if ($hadHyp) { $env:HYPOTHESIS_PROFILE = $prevHyp } else { Remove-Item Env:HYPOTHESIS_PROFILE -ErrorAction SilentlyContinue }
    if ($hadCov) { $env:COVERAGE_FILE = $prevCov } else { Remove-Item Env:COVERAGE_FILE -ErrorAction SilentlyContinue }
    if ($tmpDiff) { Remove-Item -LiteralPath $tmpDiff -Force -ErrorAction SilentlyContinue }
}
