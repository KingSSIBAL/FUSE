set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command"]

default: check

fast: py-fast drift ui-fast rust-fast

check: py drift ui rust

audit:
    cargo deny --manifest-path apps/desktop/src-tauri/Cargo.toml --locked check --hide-inclusion-graph advisories licenses bans sources
    uv run --frozen --directory engine pip-audit --local --desc off
    pnpm audit --prod --audit-level=high

e2e: check
    uv run --frozen --directory engine pytest tests/integration -m "lowmem or accuracy" --tb=short -q
    pnpm --dir apps/desktop test:e2e

py-lint:
    uv run --frozen --directory engine ruff check . ../tools
    uv run --frozen --directory engine ruff format --check . ../tools
    uv run --frozen --directory engine ruff check tests --config ruff-private-imports.toml
    uv run --frozen --directory engine mypy src tests ../tools
    uv run --frozen --directory engine lint-imports
    uv run --frozen --directory engine deptry src
    uv run --frozen --directory engine vulture src ../tools
    uv run --frozen --directory engine python ../tools/check_splink_compat.py
    uv run --frozen --directory engine python ../tools/check_academic_site.py

py-fast: py-lint
    uv run --frozen --directory engine pytest tests/unit --tb=short -q

py: py-lint
    # Run cold-start timing test serially so -n auto worker contention doesn't skew <1.8s boot check
    uv run --frozen --directory engine pytest -n auto tests/unit tests/integration -m "not lowmem and not accuracy and not contract" -k "not test_p15_cold_start_fast_boot_deferred_warmup_and_rss_cap" --cov=fused_engine --cov-branch --tb=short -q
    uv run --frozen --directory engine pytest tests/unit/test_core_runtime.py -k "test_p15_cold_start_fast_boot_deferred_warmup_and_rss_cap" --cov=fused_engine --cov-branch --cov-append --cov-fail-under=90 --tb=short -q
    uv run --frozen --directory engine pytest tests/contract -m "contract" --tb=short -q

drift:
    uv run --frozen --directory engine python ../tools/check_drift.py

ui-fast:
    pnpm --dir apps/desktop typecheck
    pnpm --dir apps/desktop lint
    pnpm --dir apps/desktop exec knip

ui: ui-fast
    pnpm --dir apps/desktop run test:coverage
    pnpm --dir apps/desktop build
    $py = if (Test-Path "engine/.venv/Scripts/python.exe") { "engine/.venv/Scripts/python.exe" } else { "python" }; & $py tools/check_drift.py --bundle-only

_rust-static:
    cargo fmt --manifest-path apps/desktop/src-tauri/Cargo.toml --check
    cargo fetch --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --target x86_64-pc-windows-msvc
    cargo deny --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --offline check --hide-inclusion-graph licenses bans
    cargo machete apps/desktop/src-tauri

_with-rust-dist +steps:
    $hadDist = Test-Path "apps/desktop/dist"; \
    if (-not $hadDist) { powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/swarm_worktree.ps1 -Slice rust; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }; \
    $isStub = (-not $hadDist) -and (-not (Test-Path "apps/desktop/dist/assets")); \
    try { \
        foreach ($s in '{{steps}}'.Split(' ')) { \
            if ($s -eq 'clippy') { cargo clippy --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --all-targets -- -D warnings } \
            elseif ($s -eq 'test') { cargo test --manifest-path apps/desktop/src-tauri/Cargo.toml --locked }; \
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } \
        } \
    } finally { if ($isStub) { Remove-Item -Recurse -Force "apps/desktop/dist" -ErrorAction SilentlyContinue } }

rust-fast: _rust-static (_with-rust-dist "clippy")

verify-rust: (_with-rust-dist "clippy test")

rust: _rust-static verify-rust

verify-py +paths:
    $items = @('{{paths}}'.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries) | ForEach-Object { \
        $n = ($_ -replace '^[.][/\\]', '') -replace '\\', '/'; \
        if ($n -eq 'engine') { '.' } elseif ($n -like 'engine/*') { $n.Substring(7) } elseif ($n -eq 'tools' -or $n -like 'tools/*') { '../' + $n } else { $n } \
    }); \
    $tmp = Join-Path $env:TEMP ("fuse-py-" + [guid]::NewGuid().ToString("N").Substring(0, 8)); \
    New-Item -ItemType Directory -Path $tmp -Force | Out-Null; \
    $env:COVERAGE_FILE = Join-Path $tmp ".coverage"; \
    try { \
        uv run --frozen --directory engine ruff check @items; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; \
        uv run --frozen --directory engine ruff format --check @items; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; \
        uv run --frozen --directory engine mypy @items; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; \
        $testItems = @($items | Where-Object { $_ -eq 'tests' -or $_ -like 'tests/*' }); \
        if ($testItems.Count -gt 0) { uv run --frozen --directory engine ruff check @testItems --config ruff-private-imports.toml; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }; \
        $pytestTargets = [System.Collections.Generic.List[string]]::new(); \
        foreach ($t in $testItems) { $pytestTargets.Add($t) }; \
        $unitDir = Join-Path (Resolve-Path 'engine').Path 'tests\unit'; \
        foreach ($tl in @($items | Where-Object { $_ -like '../tools/*.py' })) { \
            $tPath = Join-Path $unitDir ("test_" + [System.IO.Path]::GetFileNameWithoutExtension($tl) + ".py"); \
            if (Test-Path -LiteralPath $tPath) { $pytestTargets.Add("tests/unit/" + (Split-Path -Leaf $tPath)) } \
        }; \
        $srcItems = @($items | Where-Object { $_ -eq 'src' -or $_ -like 'src/*' }); \
        if ($srcItems.Count -gt 0) { \
            $unitFiles = @(Get-ChildItem -LiteralPath $unitDir -Recurse -Filter 'test_*.py' -File); \
            foreach ($s in $srcItems) { \
                if ($s -eq 'src' -or $s -eq 'src/fused_engine') { $pytestTargets.Add('tests/unit'); continue }; \
                $stem = [System.IO.Path]::GetFileNameWithoutExtension($s); \
                $parent = [System.IO.Path]::GetFileName((Split-Path -Parent $s)); \
                $key = if ($stem -eq '__init__') { $parent } else { $stem }; \
                if ($key -eq 'splink_layer') { $key = 'splink' }; \
                $matched = @($unitFiles | Where-Object { ($_.BaseName -like "*$key*") -or (Select-String -LiteralPath $_.FullName -Pattern "\b$key\b" -Quiet) }); \
                if ($matched.Count -gt 0) { \
                    $engRoot = (Resolve-Path 'engine').Path.TrimEnd('\', '/') + '\'; \
                    foreach ($m in $matched) { $pytestTargets.Add(($m.FullName.Replace($engRoot, '') -replace '\\', '/')) } \
                } else { $pytestTargets.Add('tests/unit') } \
            } \
        }; \
        $uniqueTargets = @($pytestTargets | Select-Object -Unique); \
        if ($uniqueTargets.Count -gt 0) { uv run --frozen --directory engine pytest @uniqueTargets -o "cache_dir=$(Join-Path $tmp 'pytest_cache')" --tb=short -q; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } } \
    } finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }

verify-ui +paths:
    $items = @('{{paths}}'.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries) | ForEach-Object { ($_ -replace '^[.][/\\]', '') -replace '^apps[/\\]desktop[/\\]', '' -replace '\\', '/' }); pnpm --dir apps/desktop typecheck; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; pnpm --dir apps/desktop exec eslint @items --max-warnings=0 --no-warn-ignored; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; pnpm --dir apps/desktop exec vitest related --run --passWithNoTests @items; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

mutate $modules="comparisons,blocking,normalize,cluster,review,splink_layer" $test="" $workers="4" $diff="" $shard="":
    $rawMods = $env:modules; $rawTest = $env:test; $rawDiff = $env:diff; $rawShard = $env:shard; $wCount = 0; \
    if ([string]::IsNullOrWhiteSpace($rawMods)) { Write-Error "No modules provided"; exit 1 }; \
    if (-not [int]::TryParse($env:workers, [ref]$wCount) -or $wCount -lt 1 -or $wCount -gt 16) { Write-Error "Invalid workers count (must be 1..16): $($env:workers)"; exit 1 }; \
    if (-not [string]::IsNullOrWhiteSpace($rawShard)) { \
        if ($rawShard -cnotmatch '^[0-9]+/[0-9]+$') { Write-Error "Invalid shard spec (expected K/N): $rawShard"; exit 1 }; \
        $sp = $rawShard.Split('/'); if ([int]$sp[1] -lt 1 -or [int]$sp[0] -ge [int]$sp[1]) { Write-Error "Shard out of range (need 0 <= K < N, N >= 1): $rawShard"; exit 1 } \
    }; \
    $modMap = @{ \
        "comparisons" = "tests/unit/test_matching_rules.py"; \
        "blocking" = "tests/unit/test_blocking_rules.py tests/unit/test_blocking_skew_and_cache.py"; \
        "normalize" = "tests/unit/test_normalize.py"; \
        "cluster" = "tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_correlation.py tests/unit/test_cluster_metrics.py tests/unit/test_cluster_incremental.py tests/unit/test_cluster_runner.py tests/unit/test_cluster_hairball_types.py"; \
        "cluster/correlation" = "tests/unit/test_cluster_correlation.py"; \
        "cluster/incremental" = "tests/unit/test_cluster_incremental.py tests/unit/test_cluster_active_nodes.py"; \
        "cluster/runner" = "tests/unit/test_cluster_runner.py tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_metrics.py tests/unit/test_cluster_hairball_types.py tests/unit/test_cluster_correlation.py"; \
        "review" = "tests/unit/test_review_queue.py tests/unit/test_review_labels.py tests/unit/test_review_holdout.py tests/unit/test_review_slt.py"; \
        "splink_layer" = "tests/unit/test_splink_settings.py tests/unit/test_splink_training.py tests/unit/test_splink_slt.py tests/unit/test_splink_predict_tf.py"; \
        "splink_layer/cluster" = "tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_metrics.py tests/unit/test_cluster_hairball_types.py"; \
        "splink_layer/predict" = "tests/unit/test_splink_predict_tf.py tests/unit/test_predict_blocking.py tests/unit/test_predict_scoring.py tests/unit/test_splink_and_hygiene.py"; \
        "splink_layer/settings" = "tests/unit/test_splink_settings.py tests/unit/test_matching_rules.py tests/unit/test_blocking_rules.py"; \
        "splink_layer/slt_scoring" = "tests/unit/test_splink_slt.py tests/unit/test_review_slt.py"; \
        "splink_layer/tf" = "tests/unit/test_splink_predict_tf.py"; \
        "splink_layer/training" = "tests/unit/test_splink_training.py tests/unit/test_training.py tests/unit/test_training_retrain.py"; \
        "splink_layer/_compat" = "tests/unit/test_splink_and_hygiene.py tests/unit/test_splink_settings.py tests/unit/test_splink_slt.py tests/unit/test_splink_training.py tests/unit/test_cluster_metrics.py"; \
        "training" = "tests/unit/test_training.py tests/unit/test_training_retrain.py"; \
        "predict" = "tests/unit/test_predict_blocking.py tests/unit/test_predict_scoring.py tests/unit/test_predict_runner.py"; \
        "export" = "tests/unit/test_ingest_and_export.py"; \
        "ingest" = "tests/unit/test_ingest_and_export.py"; \
        "profile" = "tests/unit/test_profile.py"; \
        "governor" = "tests/unit/test_core_runtime.py"; \
        "sqlutil" = "tests/unit/test_sqlutil.py"; \
        "storage" = "tests/unit/test_storage.py tests/unit/test_storage_hydration.py"; \
        "storage/database" = "tests/unit/test_storage.py tests/unit/test_api_deps_and_unicode.py"; \
        "storage/models" = "tests/unit/test_storage.py tests/unit/test_storage_hydration.py"; \
        "storage/store" = "tests/unit/test_storage.py tests/unit/test_storage_hydration.py"; \
        "jobs" = "tests/unit/test_jobs.py tests/unit/test_jobs_lifecycle.py tests/unit/test_jobs_recovery.py tests/unit/test_observability.py"; \
        "jobs/context" = "tests/unit/test_jobs.py tests/unit/test_jobs_lifecycle.py tests/unit/test_jobs_recovery.py"; \
        "jobs/events" = "tests/unit/test_jobs.py tests/unit/test_jobs_lifecycle.py tests/unit/test_observability.py"; \
        "jobs/manager" = "tests/unit/test_jobs.py tests/unit/test_jobs_lifecycle.py tests/unit/test_jobs_recovery.py tests/unit/test_observability.py"; \
        "libraries" = "tests/unit/test_libraries.py tests/unit/api/test_normalize_and_libraries.py"; \
        "api/deps" = "tests/unit/test_api_deps_and_unicode.py tests/unit/test_core_runtime.py tests/unit/test_guards_and_schemas.py tests/unit/api/test_projects.py"; \
        "app" = "tests/unit/test_core_runtime.py tests/unit/test_guards_and_schemas.py tests/unit/test_api_deps_and_unicode.py tests/unit/test_splink_and_hygiene.py"; \
        "cache" = "tests/unit/test_observability.py"; \
        "errors" = "tests/unit/test_guards_and_schemas.py tests/unit/test_splink_and_hygiene.py"; \
        "logging" = "tests/unit/test_core_runtime.py tests/unit/test_observability.py"; \
        "presets" = "tests/unit/test_ingest_and_export.py tests/unit/test_matching_rules.py tests/unit/api/test_projects.py"; \
        "api/responses" = "tests/unit/test_guards_and_schemas.py tests/unit/test_splink_and_hygiene.py"; \
        "api/routers/blocking" = "tests/unit/api/test_blocking_and_comparisons.py"; \
        "api/routers/charts" = "tests/unit/api/test_charts.py"; \
        "api/routers/comparisons" = "tests/unit/api/test_blocking_and_comparisons.py"; \
        "api/routers/dashboard" = "tests/unit/api/test_dashboard.py tests/unit/test_dashboard_metrics.py tests/unit/test_review_holdout.py"; \
        "api/routers/ingest" = "tests/unit/api/test_ingest.py"; \
        "api/routers/libraries" = "tests/unit/api/test_normalize_and_libraries.py"; \
        "api/routers/normalize" = "tests/unit/api/test_normalize_and_libraries.py"; \
        "api/routers/outputs" = "tests/unit/api/test_outputs.py"; \
        "api/routers/predict" = "tests/unit/api/test_predict.py"; \
        "api/routers/profile" = "tests/unit/api/test_profile.py"; \
        "api/routers/projects" = "tests/unit/api/test_projects.py"; \
        "api/routers/review" = "tests/unit/api/test_review.py tests/unit/api/test_review_labels.py tests/unit/test_review_labels.py"; \
        "api/routers/system" = "tests/unit/api/test_system.py tests/unit/test_observability.py"; \
        "api/routers/training" = "tests/unit/api/test_training.py" \
    }; \
    $repoRoot = (Get-Location).Path; $tmpDiff = $null; $diffFileArg = $null; \
    $prevHyp = $env:HYPOTHESIS_PROFILE; $hadHyp = Test-Path Env:HYPOTHESIS_PROFILE; \
    try { \
        $env:HYPOTHESIS_PROFILE = "mutate"; \
        if (-not [string]::IsNullOrWhiteSpace($rawDiff)) { \
            if ($rawDiff -cnotmatch '^[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*(?:\.\.\.?[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*)?$') { Write-Error "Invalid diff ref or path: $rawDiff"; exit 1 }; \
            if (-not $rawDiff.Contains('..') -and (Test-Path -LiteralPath $rawDiff -PathType Leaf)) { $diffFileArg = (Resolve-Path -LiteralPath $rawDiff).Path } else { \
                $tmpDiff = Join-Path $env:TEMP ("cr-diff-" + [guid]::NewGuid().ToString("N").Substring(0, 8) + ".diff"); \
                $diffLines = & git diff -U0 $rawDiff; if ($LASTEXITCODE -ne 0) { Write-Error "git diff failed for ref: $rawDiff"; exit 1 }; \
                [System.IO.File]::WriteAllLines($tmpDiff, @($diffLines), [System.Text.UTF8Encoding]::new($false)); \
                $diffFileArg = $tmpDiff \
            } \
        }; \
        foreach ($entry in $rawMods.Split(',')) { \
            $rawMod = $entry.Trim(); \
            if ([string]::IsNullOrWhiteSpace($rawMod) -or $rawMod -cnotmatch '^[A-Za-z0-9_./-]+$' -or $rawMod.Contains('..') -or $rawMod.StartsWith('/')) { Write-Error "Invalid module path: $rawMod"; exit 1 }; \
            $mod = $rawMod -replace '\.py$', ''; \
            if (Test-Path "engine/src/fused_engine/$mod" -PathType Container) { $modPath = "src/fused_engine/$mod" } elseif (Test-Path "engine/src/fused_engine/$mod.py" -PathType Leaf) { $modPath = "src/fused_engine/$mod.py" } else { Write-Error "Module not found: $mod"; exit 1 }; \
            if (-not [string]::IsNullOrWhiteSpace($rawTest)) { \
                foreach ($tok in $rawTest.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries)) { \
                    if ($tok -cnotmatch '^[A-Za-z0-9_./-]+$' -or $tok.Contains('..') -or $tok.StartsWith('/') -or -not (Test-Path "engine/$tok")) { Write-Error "Invalid or missing test path: $tok"; exit 1 } \
                }; \
                $testArg = $rawTest \
            } elseif ($modMap.ContainsKey($mod)) { $testArg = $modMap[$mod] } else { $testArg = "tests/unit" }; \
            $id = [guid]::NewGuid().ToString("N").Substring(0, 8); \
            $tmp = Join-Path $env:TEMP "cr-$id"; \
            New-Item -ItemType Directory -Path $tmp -Force | Out-Null; \
            $procs = [System.Collections.Generic.List[System.Diagnostics.Process]]::new(); \
            $wDirs = [System.Collections.Generic.List[string]]::new(); \
            try { \
                $cfg = Join-Path $tmp "cr.toml"; $db = Join-Path $tmp "cr.sqlite"; \
                $localLines = @("[cosmic-ray]", "module-path = `"$modPath`"", "timeout = 120.0", "excluded-modules = []", "test-command = `".venv/Scripts/python.exe -m pytest $testArg -x -q --tb=no -p no:cov`"", "", "[cosmic-ray.distributor]", 'name = "local"'); \
                [System.IO.File]::WriteAllLines($cfg, $localLines, [System.Text.UTF8Encoding]::new($false)); \
                uv run --frozen --directory engine cosmic-ray init $cfg $db; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; \
                $filterArgs = @("../tools/cr_filter_annotations.py", $db); \
                if ($diffFileArg) { $filterArgs += @("--diff-file", $diffFileArg, "--repo-root", $repoRoot) }; \
                if (-not [string]::IsNullOrWhiteSpace($rawShard)) { $filterArgs += @("--shard", $rawShard) }; \
                uv run --frozen --directory engine python @filterArgs; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; \
                $remRaw = uv run --frozen --directory engine python -c "import sqlite3, sys; con = sqlite3.connect(sys.argv[1]); print(con.execute('SELECT COUNT(*) FROM work_items').fetchone()[0]); con.close()" $db; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; \
                if ([int]"$remRaw".Trim() -eq 0) { \
                    Write-Output "No mutants remaining for $modPath after filtering; skipping exec and cr-rate." \
                } else { \
                    if ($wCount -gt 1) { \
                        $venvPy = ((Resolve-Path "engine/.venv/Scripts/python.exe").Path -replace '\\', '/'); \
                        $crExe = (Resolve-Path "engine/.venv/Scripts/cosmic-ray.exe").Path; \
                        $testAbs = (@($testArg.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries) | ForEach-Object { "'" + ((Resolve-Path "engine/$_").Path -replace '\\', '/') + "'" }) -join ' '); \
                        $urls = [System.Collections.Generic.List[string]]::new(); \
                        for ($i = 0; $i -lt $wCount; $i++) { \
                            $wDir = Join-Path $repoRoot ".cr-tmp-$id-w$i"; New-Item -ItemType Directory -Path $wDir -Force | Out-Null; $wDirs.Add($wDir); \
                            Copy-Item -LiteralPath "engine/src" -Destination (Join-Path $wDir "src") -Recurse -Force; \
                            Get-ChildItem -Path (Join-Path $wDir "src") -Directory -Filter "__pycache__" -Recurse | Remove-Item -Recurse -Force; \
                            Copy-Item -LiteralPath "engine/pyproject.toml" -Destination (Join-Path $wDir "pyproject.toml") -Force; \
                            $l = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0); $l.Start(); $port = ([System.Net.IPEndPoint]$l.LocalEndpoint).Port; $l.Stop(); \
                            $psi = [System.Diagnostics.ProcessStartInfo]::new($crExe, "http-worker --port $port"); \
                            $psi.WorkingDirectory = $wDir; $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true; \
                            $psi.Environment["PYTHONPATH"] = (Join-Path $wDir "src"); $psi.Environment["PYTHONDONTWRITEBYTECODE"] = "1"; $psi.Environment["HYPOTHESIS_PROFILE"] = "mutate"; \
                            $proc = [System.Diagnostics.Process]::Start($psi); $procs.Add($proc); \
                            $ready = $false; for ($t = 0; $t -lt 300; $t++) { \
                                if ($proc.HasExited) { Write-Error "cosmic-ray http-worker exited early (code $($proc.ExitCode))"; exit 1 }; \
                                $c = [System.Net.Sockets.TcpClient]::new(); \
                                try { $c.Connect([System.Net.IPAddress]::Loopback, $port); $ready = $true; break } catch {} finally { $c.Dispose() }; \
                                Start-Sleep -Milliseconds 50 \
                            }; \
                            if (-not $ready) { Write-Error "Timed out waiting for cosmic-ray http-worker on port $port"; exit 1 }; \
                            $urls.Add("`"http://127.0.0.1:$port`"") \
                        }; \
                        $urlList = $urls -join ", "; \
                        $httpLines = @("[cosmic-ray]", "module-path = `"$modPath`"", "timeout = 120.0", "excluded-modules = []", "test-command = `"'$venvPy' -m pytest -c pyproject.toml --rootdir=. $testAbs -x -q --tb=no -p no:cov`"", "", "[cosmic-ray.distributor]", 'name = "http"', "", "[cosmic-ray.distributor.http]", "worker-urls = [$urlList]"); \
                        [System.IO.File]::WriteAllLines($cfg, $httpLines, [System.Text.UTF8Encoding]::new($false)) \
                    }; \
                    uv run --frozen --directory engine cosmic-ray baseline $cfg; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; \
                    uv run --frozen --directory engine cosmic-ray exec $cfg $db; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; \
                    uv run --frozen --directory engine cr-report $db; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; \
                    uv run --frozen --directory engine cr-rate --fail-over 10 $db; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } \
                } \
            } finally { \
                foreach ($p in $procs) { try { if (-not $p.HasExited) { & taskkill /PID $p.Id /T /F 2>$null | Out-Null; $null = $p.WaitForExit(2000) } } catch {} finally { $p.Dispose() } }; \
                foreach ($wd in $wDirs) { Remove-Item -Recurse -Force $wd -ErrorAction SilentlyContinue }; \
                Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue \
            } \
        } \
    } finally { \
        if ($hadHyp) { $env:HYPOTHESIS_PROFILE = $prevHyp } else { Remove-Item Env:HYPOTHESIS_PROFILE -ErrorAction SilentlyContinue }; \
        if ($tmpDiff) { Remove-Item -LiteralPath $tmpDiff -Force -ErrorAction SilentlyContinue } \
    }

mutate-ui $files="":
    if ([string]::IsNullOrWhiteSpace($env:files)) { pnpm --dir apps/desktop exec stryker run } else { $items = @($env:files -split '[,\s]+' | Where-Object { $_ } | ForEach-Object { ($_ -replace '^[.][/\\]', '') -replace '^apps[/\\]desktop[/\\]', '' -replace '\\', '/' }); foreach ($ex in @('!src/**/*.test.ts', '!src/**/*.test.tsx')) { if ($items -notcontains $ex) { $items += $ex } }; $mutateList = $items -join ','; pnpm --dir apps/desktop exec stryker run --mutate "$mutateList" }

mutate-rust $diff="" $jobs="4" $extra="":
    $rawDiff = $env:diff; $rawExtra = $env:extra; $wJobs = 0; \
    if (-not [int]::TryParse($env:jobs, [ref]$wJobs) -or $wJobs -lt 1 -or $wJobs -gt 16) { Write-Error "Invalid jobs count (must be 1..16): $($env:jobs)"; exit 1 }; \
    $prevCases = $env:PROPTEST_CASES; $hadPrev = Test-Path Env:PROPTEST_CASES; \
    $prevPy = $env:FUSED_PYTHON_PATH; $hadPy = Test-Path Env:FUSED_PYTHON_PATH; \
    $prevStub = $env:FUSE_ALLOW_STUB_DIST; $hadStub = Test-Path Env:FUSE_ALLOW_STUB_DIST; \
    $tmpDiff = $null; \
    try { \
        $env:PROPTEST_CASES = "32"; \
        $env:FUSE_ALLOW_STUB_DIST = "1"; \
        if (-not $hadPy -and (Test-Path -LiteralPath "engine/.venv/Scripts/python.exe" -PathType Leaf)) { $env:FUSED_PYTHON_PATH = (Resolve-Path "engine/.venv/Scripts/python.exe").Path }; \
        $argsList = @("mutants", "--manifest-path", "apps/desktop/src-tauri/Cargo.toml", "-j", "$wJobs"); \
        if (-not [string]::IsNullOrWhiteSpace($rawDiff)) { \
            if ($rawDiff -cnotmatch '^[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*(?:\.\.\.?[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*)?$') { Write-Error "Invalid diff ref or path: $rawDiff"; exit 1 }; \
            if (-not $rawDiff.Contains('..') -and (Test-Path -LiteralPath $rawDiff -PathType Leaf)) { $argsList += @("--in-diff", $rawDiff) } else { \
                $tmpDiff = Join-Path $env:TEMP ("mutants-" + [guid]::NewGuid().ToString("N").Substring(0, 8) + ".diff"); \
                $diffLines = & git diff $rawDiff; if ($LASTEXITCODE -ne 0) { Write-Error "git diff failed for ref: $rawDiff"; exit 1 }; \
                [System.IO.File]::WriteAllLines($tmpDiff, @($diffLines), [System.Text.UTF8Encoding]::new($false)); \
                $argsList += @("--in-diff", $tmpDiff) \
            } \
        }; \
        if (-not [string]::IsNullOrWhiteSpace($rawExtra)) { $argsList += @($rawExtra.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries)) }; \
        & cargo @argsList; $rc = $LASTEXITCODE; \
        if ($rc -eq 0) { exit 0 }; \
        if (($rc -in @(2, 3)) -and (Test-Path -LiteralPath "mutants.out/outcomes.json" -PathType Leaf)) { \
            $data = Get-Content -LiteralPath "mutants.out/outcomes.json" -Raw | ConvertFrom-Json; \
            $caught = 0; $timeout = 0; $missed = 0; $unviable = 0; \
            foreach ($o in $data.outcomes) { \
                switch ($o.summary) { \
                    "CaughtMutant" { $caught++ } \
                    "Timeout" { $timeout++ } \
                    "MissedMutant" { $missed++ } \
                    "Unviable" { $unviable++ } \
                } \
            }; \
            $tested = $caught + $timeout + $missed; \
            $killRate = if ($tested -gt 0) { [math]::Round(100.0 * ($caught + $timeout) / $tested, 2) } else { 100.0 }; \
            Write-Output "cargo-mutants summary: caught=$caught timeout=$timeout missed=$missed unviable=$unviable kill_rate=$killRate% (threshold >= 90%)"; \
            if ($tested -gt 0 -and $killRate -ge 90.0) { exit 0 } else { exit 1 } \
        }; \
        exit $rc \
    } finally { \
        if ($hadPrev) { $env:PROPTEST_CASES = $prevCases } else { Remove-Item Env:PROPTEST_CASES -ErrorAction SilentlyContinue }; \
        if ($hadPy) { $env:FUSED_PYTHON_PATH = $prevPy } else { Remove-Item Env:FUSED_PYTHON_PATH -ErrorAction SilentlyContinue }; \
        if ($hadStub) { $env:FUSE_ALLOW_STUB_DIST = $prevStub } else { Remove-Item Env:FUSE_ALLOW_STUB_DIST -ErrorAction SilentlyContinue }; \
        if ($tmpDiff) { Remove-Item -LiteralPath $tmpDiff -Force -ErrorAction SilentlyContinue } \
    }
