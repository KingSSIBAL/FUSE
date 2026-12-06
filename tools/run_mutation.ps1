# FUSE Python Mutation Testing Runner (Cosmic Ray + cr_filter_annotations.py)
[CmdletBinding()]
param(
    [string]$Modules = $(if ($null -ne $env:modules) { $env:modules } else { "comparisons,blocking,normalize,cluster,review,splink_layer" }),
    [string]$Test = $(if ($null -ne $env:test) { $env:test } else { "" }),
    [string]$Workers = $(if ($null -ne $env:workers) { $env:workers } else { "4" }),
    [string]$Diff = $(if ($null -ne $env:diff) { $env:diff } else { "" }),
    [string]$Shard = $(if ($null -ne $env:shard) { $env:shard } else { "" })
)
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false

function Invoke-NativeAllowStderr([scriptblock]$Command) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Command } finally { $ErrorActionPreference = $prev }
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

$modMap = @{
    "comparisons" = "tests/unit/test_matching_rules.py tests/unit/test_comparisons.py"
    "blocking" = "tests/unit/test_blocking_rules.py tests/unit/test_blocking_skew_and_cache.py tests/unit/test_blocking_metablocking.py"
    "normalize" = "tests/unit/test_normalize.py"
    "cluster" = "tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_correlation.py tests/unit/test_cluster_ktruss_confidence.py tests/unit/test_cluster_metrics.py tests/unit/test_cluster_incremental.py tests/unit/test_incremental_drift_online_em.py tests/unit/test_cluster_runner.py tests/unit/test_cluster_hairball_types.py tests/unit/test_cluster_sbl.py"
    "cluster/correlation" = "tests/unit/test_cluster_correlation.py tests/unit/test_cluster_ktruss_confidence.py"
    "cluster/incremental" = "tests/unit/test_cluster_incremental.py tests/unit/test_cluster_active_nodes.py tests/unit/test_incremental_drift_online_em.py"
    "cluster/incremental_common" = "tests/unit/test_cluster_incremental.py tests/unit/test_cluster_active_nodes.py"
    "cluster/incremental_drift" = "tests/unit/test_incremental_drift_online_em.py tests/unit/test_cluster_incremental.py"
    "cluster/incremental_persist" = "tests/unit/test_cluster_incremental.py tests/unit/test_cluster_runner.py"
    "cluster/incremental_scoring" = "tests/unit/test_cluster_incremental.py tests/unit/test_cluster_active_nodes.py"
    "cluster/incremental_subgraph" = "tests/unit/test_cluster_incremental.py tests/unit/test_cluster_active_nodes.py"
    "cluster/metrics" = "tests/unit/test_cluster_metrics.py tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_hairball_types.py tests/unit/test_cluster_runner.py tests/unit/test_dashboard_metrics.py"
    "cluster/persist" = "tests/unit/test_cluster_runner.py tests/unit/test_cluster_incremental.py tests/unit/api/test_outputs.py"
    "cluster/runner" = "tests/unit/test_cluster_runner.py tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_metrics.py tests/unit/test_cluster_hairball_types.py tests/unit/test_cluster_correlation.py tests/unit/test_cluster_sbl.py"
    "review" = "tests/unit/test_review_queue.py tests/unit/test_review_labels.py tests/unit/test_review_holdout.py tests/unit/test_review_slt.py tests/unit/test_review_active_cleanlab.py"
    "review/calibration" = "tests/unit/test_review_active_cleanlab.py"
    "review/holdout" = "tests/unit/test_review_holdout.py tests/unit/api/test_review.py"
    "review/oasis" = "tests/unit/test_review_active_cleanlab.py"
    "review/sampling" = "tests/unit/test_review_queue.py tests/unit/test_review_holdout.py tests/unit/test_review_labels.py tests/unit/test_review_slt.py"
    "splink_layer" = "tests/unit/test_splink_settings.py tests/unit/test_splink_training.py tests/unit/test_splink_slt.py tests/unit/test_splink_predict_tf.py tests/unit/test_cluster_sbl.py"
    "splink_layer/charts" = "tests/unit/test_splink_training.py tests/unit/api/test_charts.py"
    "splink_layer/cluster" = "tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_metrics.py tests/unit/test_cluster_hairball_types.py tests/unit/test_cluster_sbl.py"
    "splink_layer/em" = "tests/unit/test_splink_training.py tests/unit/test_training.py tests/unit/test_training_retrain.py"
    "splink_layer/evaluation" = "tests/unit/test_splink_training.py tests/unit/test_training.py tests/unit/test_training_retrain.py"
    "splink_layer/predict" = "tests/unit/test_splink_predict_tf.py tests/unit/test_predict_blocking.py tests/unit/test_predict_scoring.py tests/unit/test_splink_and_hygiene.py"
    "splink_layer/settings" = "tests/unit/test_splink_settings.py tests/unit/test_matching_rules.py tests/unit/test_comparisons.py tests/unit/test_blocking_rules.py"
    "splink_layer/slt_scoring" = "tests/unit/test_splink_slt.py tests/unit/test_review_slt.py"
    "splink_layer/tf" = "tests/unit/test_splink_predict_tf.py"
    "splink_layer/training" = "tests/unit/test_splink_training.py tests/unit/test_training.py tests/unit/test_training_retrain.py"
    "splink_layer/type_align" = "tests/unit/test_splink_training.py tests/unit/test_training.py tests/unit/test_training_retrain.py"
    "splink_layer/_compat" = "tests/unit/test_splink_and_hygiene.py tests/unit/test_splink_settings.py tests/unit/test_splink_slt.py tests/unit/test_splink_training.py tests/unit/test_cluster_metrics.py"
    "training" = "tests/unit/test_training.py tests/unit/test_training_retrain.py"
    "training/model_registry" = "tests/unit/test_training.py tests/unit/test_training_retrain.py"
    "training/retrain" = "tests/unit/test_training_retrain.py tests/unit/test_training.py"
    "training/training_runner" = "tests/unit/test_training.py tests/unit/test_training_retrain.py"
    "predict" = "tests/unit/test_predict_blocking.py tests/unit/test_predict_scoring.py tests/unit/test_predict_runner.py"
    "export" = "tests/unit/test_ingest_and_export.py tests/unit/test_export_fd_survivorship_mi.py tests/unit/test_export_security.py"
    "ingest" = "tests/unit/test_ingest_and_export.py tests/unit/api/test_ingest.py"
    "profile" = "tests/unit/test_profile.py"
    "governor" = "tests/unit/test_core_runtime.py"
    "sqlutil" = "tests/unit/test_sqlutil.py"
    "storage" = "tests/unit/test_storage.py tests/unit/test_storage_hydration.py"
    "storage/database" = "tests/unit/test_storage.py tests/unit/test_api_deps_and_unicode.py"
    "storage/models" = "tests/unit/test_storage.py tests/unit/test_storage_hydration.py"
    "storage/store" = "tests/unit/test_storage.py tests/unit/test_storage_hydration.py tests/unit/test_storage_resilience.py"
    "storage/duckdb_runtime" = "tests/unit/test_storage.py tests/unit/test_storage_hydration.py tests/unit/test_storage_resilience.py"
    "storage/manifest" = "tests/unit/test_storage_resilience.py"
    "storage/udfs" = "tests/unit/test_storage.py tests/unit/test_normalize.py"
    "jobs" = "tests/unit/test_jobs.py tests/unit/test_jobs_lifecycle.py tests/unit/test_jobs_recovery.py tests/unit/test_observability.py"
    "jobs/context" = "tests/unit/test_jobs.py tests/unit/test_jobs_lifecycle.py tests/unit/test_jobs_recovery.py"
    "jobs/events" = "tests/unit/test_jobs.py tests/unit/test_jobs_lifecycle.py tests/unit/test_observability.py"
    "jobs/manager" = "tests/unit/test_jobs.py tests/unit/test_jobs_lifecycle.py tests/unit/test_jobs_recovery.py tests/unit/test_observability.py"
    "libraries" = "tests/unit/test_libraries.py tests/unit/api/test_normalize_and_libraries.py"
    "api/deps" = "tests/unit/test_api_deps_and_unicode.py tests/unit/test_core_runtime.py tests/unit/test_guards_and_schemas.py tests/unit/api/test_projects.py"
    "app" = "tests/unit/test_core_runtime.py tests/unit/test_guards_and_schemas.py tests/unit/test_api_deps_and_unicode.py tests/unit/test_splink_and_hygiene.py"
    "cache" = "tests/unit/test_observability.py"
    "errors" = "tests/unit/test_guards_and_schemas.py tests/unit/test_splink_and_hygiene.py"
    "logging" = "tests/unit/test_core_runtime.py tests/unit/test_observability.py"
    "presets" = "tests/unit/test_ingest_and_export.py tests/unit/test_matching_rules.py tests/unit/api/test_projects.py"
    "api/responses" = "tests/unit/test_guards_and_schemas.py tests/unit/test_splink_and_hygiene.py"
    "api/routers/blocking" = "tests/unit/api/test_blocking_and_comparisons.py"
    "api/routers/charts" = "tests/unit/api/test_charts.py"
    "api/routers/comparisons" = "tests/unit/api/test_blocking_and_comparisons.py tests/unit/test_comparisons.py"
    "api/routers/dashboard" = "tests/unit/api/test_dashboard.py tests/unit/test_dashboard_metrics.py tests/unit/test_review_holdout.py"
    "api/routers/dashboard_curves" = "tests/unit/api/test_dashboard.py tests/unit/test_dashboard_metrics.py"
    "api/routers/dashboard_holdout" = "tests/unit/api/test_dashboard.py tests/unit/test_dashboard_metrics.py tests/unit/test_review_holdout.py"
    "api/routers/dashboard_holdout_context" = "tests/unit/api/test_dashboard.py tests/unit/test_dashboard_metrics.py tests/unit/test_review_holdout.py"
    "api/routers/dashboard_holdout_errors" = "tests/unit/api/test_dashboard.py tests/unit/test_dashboard_metrics.py tests/unit/test_review_holdout.py"
    "api/routers/dashboard_holdout_eval" = "tests/unit/api/test_dashboard.py tests/unit/test_dashboard_metrics.py tests/unit/test_review_holdout.py"
    "api/routers/dashboard_report" = "tests/unit/api/test_dashboard.py tests/unit/test_dashboard_metrics.py tests/unit/test_review_holdout.py"
    "api/routers/dashboard_stats" = "tests/unit/api/test_dashboard.py tests/unit/test_dashboard_metrics.py tests/unit/test_review_holdout.py"
    "api/routers/ingest" = "tests/unit/api/test_ingest.py"
    "api/routers/libraries" = "tests/unit/api/test_normalize_and_libraries.py"
    "api/routers/normalize" = "tests/unit/api/test_normalize_and_libraries.py"
    "api/routers/outputs" = "tests/unit/api/test_outputs.py tests/unit/test_export_security.py"
    "api/routers/outputs_bridges" = "tests/unit/api/test_outputs.py"
    "api/routers/outputs_clusters" = "tests/unit/api/test_outputs.py tests/unit/test_cluster_metrics.py"
    "api/routers/outputs_export" = "tests/unit/api/test_outputs.py tests/unit/test_export_security.py"
    "api/routers/predict" = "tests/unit/api/test_predict.py"
    "api/routers/profile" = "tests/unit/api/test_profile.py"
    "api/routers/projects" = "tests/unit/api/test_projects.py"
    "api/routers/projects_crud" = "tests/unit/api/test_projects.py"
    "api/routers/projects_query" = "tests/unit/api/test_projects.py"
    "api/routers/review" = "tests/unit/api/test_review.py tests/unit/api/test_review_labels.py tests/unit/test_review_labels.py tests/unit/test_review_holdout.py"
    "api/routers/review_common" = "tests/unit/api/test_review.py tests/unit/api/test_review_labels.py tests/unit/test_review_labels.py tests/unit/test_review_holdout.py"
    "api/routers/review_labels" = "tests/unit/api/test_review.py tests/unit/api/test_review_labels.py tests/unit/test_review_labels.py tests/unit/test_review_holdout.py"
    "api/routers/review_oracle" = "tests/unit/api/test_review.py tests/unit/api/test_review_labels.py tests/unit/test_review_labels.py"
    "api/routers/review_rounds" = "tests/unit/api/test_review.py tests/unit/api/test_review_labels.py tests/unit/test_review_holdout.py"
    "api/routers/review_tickets" = "tests/unit/api/test_review.py tests/unit/api/test_review_labels.py tests/unit/test_review_slt.py"
    "api/routers/system" = "tests/unit/api/test_system.py tests/unit/test_observability.py"
    "api/routers/training" = "tests/unit/api/test_training.py"
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$tmpDiff = $null
$diffFileArg = $null
$prevHyp = $env:HYPOTHESIS_PROFILE
$hadHyp = Test-Path Env:HYPOTHESIS_PROFILE

Push-Location $repoRoot
try {
    $env:HYPOTHESIS_PROFILE = "mutate"
    if (-not [string]::IsNullOrWhiteSpace($rawDiff)) {
        if (-not $rawDiff.Contains('..') -and (Test-Path -LiteralPath $rawDiff -PathType Leaf)) {
            $diffFileArg = (Resolve-Path -LiteralPath $rawDiff).Path
        } else {
            if ($rawDiff -cnotmatch '^[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*(?:\.\.\.?[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*)?$') {
                [Console]::Error.WriteLine("Invalid diff ref or path: $rawDiff")
                exit 1
            }
            $tmpDiff = Join-Path $env:TEMP ("cr-diff-" + [guid]::NewGuid().ToString("N").Substring(0, 8) + ".diff")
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
        } elseif ($modMap.ContainsKey($mod)) {
            $testArg = $modMap[$mod]
        } else {
            $testArg = "tests/unit"
        }

        $id = [guid]::NewGuid().ToString("N").Substring(0, 8)
        $tmp = Join-Path $env:TEMP "cr-$id"
        New-Item -ItemType Directory -Path $tmp -Force | Out-Null
        $procs = [System.Collections.Generic.List[System.Diagnostics.Process]]::new()
        $wDirs = [System.Collections.Generic.List[string]]::new()
        try {
            $cfg = Join-Path $tmp "cr.toml"
            $db = Join-Path $tmp "cr.sqlite"
            $localLines = @(
                "[cosmic-ray]",
                "module-path = `"$modPath`"",
                "timeout = 120.0",
                "excluded-modules = []",
                "test-command = `".venv/Scripts/python.exe -m pytest $testArg -x -q --tb=no -p no:cov`"",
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
                if ($wCount -gt 1) {
                    $venvPy = ((Resolve-Path "engine/.venv/Scripts/python.exe").Path -replace '\\', '/')
                    $crExe = (Resolve-Path "engine/.venv/Scripts/cosmic-ray.exe").Path
                    $testAbs = (@($testArg.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries) | ForEach-Object { "'" + ((Resolve-Path "engine/$_").Path -replace '\\', '/') + "'" }) -join ' ')
                    $urls = [System.Collections.Generic.List[string]]::new()
                    for ($i = 0; $i -lt $wCount; $i++) {
                        $wDir = Join-Path $repoRoot ".cr-tmp-$id-w$i"
                        New-Item -ItemType Directory -Path $wDir -Force | Out-Null
                        $wDirs.Add($wDir)
                        Copy-Item -LiteralPath "engine/src" -Destination (Join-Path $wDir "src") -Recurse -Force
                        Get-ChildItem -Path (Join-Path $wDir "src") -Directory -Filter "__pycache__" -Recurse | Remove-Item -Recurse -Force
                        Copy-Item -LiteralPath "engine/pyproject.toml" -Destination (Join-Path $wDir "pyproject.toml") -Force
                        $l = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
                        $l.Start()
                        $port = ([System.Net.IPEndPoint]$l.LocalEndpoint).Port
                        $l.Stop()
                        $psi = [System.Diagnostics.ProcessStartInfo]::new($crExe, "http-worker --port $port")
                        $psi.WorkingDirectory = $wDir
                        $psi.UseShellExecute = $false
                        $psi.CreateNoWindow = $true
                        $psi.Environment["PYTHONPATH"] = (Join-Path $wDir "src")
                        $psi.Environment["PYTHONDONTWRITEBYTECODE"] = "1"
                        $psi.Environment["HYPOTHESIS_PROFILE"] = "mutate"
                        $proc = [System.Diagnostics.Process]::Start($psi)
                        $procs.Add($proc)
                        $ready = $false
                        for ($t = 0; $t -lt 300; $t++) {
                            if ($proc.HasExited) {
                                [Console]::Error.WriteLine("cosmic-ray http-worker exited early (code $($proc.ExitCode))")
                                exit 1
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
                        if (-not $ready) {
                            [Console]::Error.WriteLine("Timed out waiting for cosmic-ray http-worker on port $port")
                            exit 1
                        }
                        $urls.Add("`"http://127.0.0.1:$port`"")
                    }
                    $urlList = $urls -join ", "
                    $httpLines = @(
                        "[cosmic-ray]",
                        "module-path = `"$modPath`"",
                        "timeout = 120.0",
                        "excluded-modules = []",
                        "test-command = `"'$venvPy' -m pytest -c pyproject.toml --rootdir=. $testAbs -x -q --tb=no -p no:cov`"",
                        "",
                        "[cosmic-ray.distributor]",
                        'name = "http"',
                        "",
                        "[cosmic-ray.distributor.http]",
                        "worker-urls = [$urlList]"
                    )
                    [System.IO.File]::WriteAllLines($cfg, $httpLines, [System.Text.UTF8Encoding]::new($false))
                }
                Invoke-NativeAllowStderr { & uv run --frozen --directory engine cosmic-ray baseline $cfg }
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                Invoke-NativeAllowStderr { & uv run --frozen --directory engine cosmic-ray exec $cfg $db }
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                Invoke-NativeAllowStderr { & uv run --frozen --directory engine cr-report $db }
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                Invoke-NativeAllowStderr { & uv run --frozen --directory engine cr-rate --fail-over 10 $db }
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            }
        } finally {
            foreach ($p in $procs) {
                try {
                    if (-not $p.HasExited) {
                        Invoke-NativeAllowStderr { & taskkill /PID $p.Id /T /F *>$null }
                        $null = $p.WaitForExit(2000)
                    }
                } catch {} finally {
                    $p.Dispose()
                }
            }
            foreach ($wd in $wDirs) { Remove-Item -Recurse -Force $wd -ErrorAction SilentlyContinue }
            Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
        }
    }
} finally {
    Pop-Location
    if ($hadHyp) { $env:HYPOTHESIS_PROFILE = $prevHyp } else { Remove-Item Env:HYPOTHESIS_PROFILE -ErrorAction SilentlyContinue }
    if ($tmpDiff) { Remove-Item -LiteralPath $tmpDiff -Force -ErrorAction SilentlyContinue }
}
