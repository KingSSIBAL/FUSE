set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command"]

default: check

fast: py-fast drift ui-fast rust-fast

hook-fast:
    uv run --frozen --directory engine ruff check . ../tools
    uv run --frozen --directory engine ruff format --check . ../tools
    pnpm --dir apps/desktop typecheck
    pnpm --dir apps/desktop lint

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
    uv run --frozen --directory engine pytest tests/unit tests/integration -m "not lowmem and not accuracy and not contract" --cov=fused_engine --cov-branch --cov-fail-under=90 --tb=short -q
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
    uv run --frozen --directory engine python ../tools/check_drift.py --bundle-only

rust-fast:
    cargo fmt --manifest-path apps/desktop/src-tauri/Cargo.toml --check
    cargo fetch --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --target x86_64-pc-windows-msvc
    cargo deny --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --offline check --hide-inclusion-graph licenses bans
    cargo machete apps/desktop/src-tauri
    $hadDist = Test-Path "apps/desktop/dist"; if (-not $hadDist) { powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/swarm_worktree.ps1 -Slice rust; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }; $isStub = (-not $hadDist) -and (-not (Test-Path "apps/desktop/dist/assets")); try { cargo clippy --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --all-targets -- -D warnings; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } } finally { if ($isStub) { Remove-Item -Recurse -Force "apps/desktop/dist" -ErrorAction SilentlyContinue } }

rust: rust-fast
    $hadDist = Test-Path "apps/desktop/dist"; if (-not $hadDist) { powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/swarm_worktree.ps1 -Slice rust; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }; $isStub = (-not $hadDist) -and (-not (Test-Path "apps/desktop/dist/assets")); try { cargo test --manifest-path apps/desktop/src-tauri/Cargo.toml --locked; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } } finally { if ($isStub) { Remove-Item -Recurse -Force "apps/desktop/dist" -ErrorAction SilentlyContinue } }

verify-py +paths:
    $items = @('{{paths}}'.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries) | ForEach-Object { $n = ($_ -replace '^[.][/\\]', '') -replace '\\', '/'; if ($n -eq 'engine') { '.' } elseif ($n -like 'engine/*') { $n.Substring(7) } elseif ($n -eq 'tools' -or $n -like 'tools/*') { '../' + $n } else { $n } }); $tmp = Join-Path $env:TEMP ("fuse-py-" + [guid]::NewGuid().ToString("N").Substring(0, 8)); New-Item -ItemType Directory -Path $tmp -Force | Out-Null; $env:COVERAGE_FILE = Join-Path $tmp ".coverage"; try { uv run --frozen --directory engine ruff check @items; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --frozen --directory engine ruff format --check @items; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --frozen --directory engine mypy @items; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; $testItems = @($items | Where-Object { $_ -eq 'tests' -or $_ -like 'tests/*' }); if ($testItems.Count -gt 0) { uv run --frozen --directory engine ruff check @testItems --config ruff-private-imports.toml; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }; $pytestTargets = [System.Collections.Generic.List[string]]::new(); foreach ($t in $testItems) { $pytestTargets.Add($t) }; $srcItems = @($items | Where-Object { $_ -eq 'src' -or $_ -like 'src/*' }); if ($srcItems.Count -gt 0) { $unitDir = Join-Path (Resolve-Path 'engine').Path 'tests\unit'; $unitFiles = @(Get-ChildItem -LiteralPath $unitDir -Recurse -Filter 'test_*.py' -File); foreach ($s in $srcItems) { if ($s -eq 'src' -or $s -eq 'src/fused_engine') { $pytestTargets.Add('tests/unit'); continue }; $stem = [System.IO.Path]::GetFileNameWithoutExtension($s); $parent = [System.IO.Path]::GetFileName((Split-Path -Parent $s)); $key = if ($stem -eq '__init__') { $parent } else { $stem }; if ($key -eq 'splink_layer') { $key = 'splink' }; $matched = @($unitFiles | Where-Object { ($_.BaseName -like "*$key*") -or (Select-String -LiteralPath $_.FullName -Pattern "\b$key\b" -Quiet) }); if ($matched.Count -gt 0) { $engRoot = (Resolve-Path 'engine').Path.TrimEnd('\', '/') + '\'; foreach ($m in $matched) { $pytestTargets.Add(($m.FullName.Replace($engRoot, '') -replace '\\', '/')) } } else { $pytestTargets.Add('tests/unit') } } }; $uniqueTargets = @($pytestTargets | Select-Object -Unique); if ($uniqueTargets.Count -gt 0) { uv run --frozen --directory engine pytest @uniqueTargets -o "cache_dir=$(Join-Path $tmp 'pytest_cache')" --tb=short -q; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } } } finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }

verify-ui +paths:
    $items = @('{{paths}}'.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries) | ForEach-Object { ($_ -replace '^[.][/\\]', '') -replace '^apps[/\\]desktop[/\\]', '' -replace '\\', '/' }); pnpm --dir apps/desktop typecheck; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; pnpm --dir apps/desktop exec eslint @items --max-warnings=0 --no-warn-ignored; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; pnpm --dir apps/desktop exec vitest related --run --passWithNoTests @items; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

verify-rust:
    $hadDist = Test-Path "apps/desktop/dist"; if (-not $hadDist) { powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/swarm_worktree.ps1 -Slice rust; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }; $isStub = (-not $hadDist) -and (-not (Test-Path "apps/desktop/dist/assets")); try { cargo clippy --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --all-targets -- -D warnings; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; cargo test --manifest-path apps/desktop/src-tauri/Cargo.toml --locked; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } } finally { if ($isStub) { Remove-Item -Recurse -Force "apps/desktop/dist" -ErrorAction SilentlyContinue } }

mutate $modules="comparisons,blocking,normalize,cluster,review,splink_layer" $test="":
    $rawMods = $env:modules; $rawTest = $env:test; if ([string]::IsNullOrWhiteSpace($rawMods)) { Write-Error "No modules provided"; exit 1 }; $modMap = @{ "comparisons" = "tests/unit/test_matching_rules.py"; "blocking" = "tests/unit/test_blocking_rules.py tests/unit/test_blocking_skew_and_cache.py"; "normalize" = "tests/unit/test_normalize.py"; "cluster" = "tests/unit/test_cluster_active_nodes.py tests/unit/test_cluster_metrics.py tests/unit/test_cluster_incremental.py tests/unit/test_cluster_runner.py tests/unit/test_cluster_hairball_types.py"; "review" = "tests/unit/test_review_queue.py tests/unit/test_review_labels.py tests/unit/test_review_holdout.py tests/unit/test_review_slt.py"; "splink_layer" = "tests/unit/test_splink_settings.py tests/unit/test_splink_training.py tests/unit/test_splink_slt.py tests/unit/test_splink_predict_tf.py" }; foreach ($entry in $rawMods.Split(',')) { $rawMod = $entry.Trim(); if ([string]::IsNullOrWhiteSpace($rawMod) -or $rawMod -cnotmatch '^[A-Za-z0-9_./-]+$' -or $rawMod.Contains('..') -or $rawMod.StartsWith('/')) { Write-Error "Invalid module path: $rawMod"; exit 1 }; $mod = $rawMod -replace '\.py$', ''; if (Test-Path "engine/src/fused_engine/$mod" -PathType Container) { $modPath = "src/fused_engine/$mod" } elseif (Test-Path "engine/src/fused_engine/$mod.py" -PathType Leaf) { $modPath = "src/fused_engine/$mod.py" } else { Write-Error "Module not found: $mod"; exit 1 }; if (-not [string]::IsNullOrWhiteSpace($rawTest)) { foreach ($tok in $rawTest.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries)) { if ($tok -cnotmatch '^[A-Za-z0-9_./-]+$' -or $tok.Contains('..') -or $tok.StartsWith('/') -or -not (Test-Path "engine/$tok")) { Write-Error "Invalid or missing test path: $tok"; exit 1 } }; $testArg = $rawTest } elseif ($modMap.ContainsKey($mod)) { $testArg = $modMap[$mod] } else { $testArg = "tests/unit" }; $tmp = Join-Path $env:TEMP ("cr-" + [guid]::NewGuid().ToString("N").Substring(0, 8)); New-Item -ItemType Directory -Path $tmp -Force | Out-Null; try { $cfg = Join-Path $tmp "cr.toml"; $db = Join-Path $tmp "cr.sqlite"; $lines = @("[cosmic-ray]", "module-path = `"$modPath`"", "timeout = 30.0", "excluded-modules = []", "test-command = `".venv/Scripts/python.exe -m pytest $testArg -x -q --tb=no`"", "", "[cosmic-ray.distributor]", 'name = "local"'); [System.IO.File]::WriteAllLines($cfg, $lines, [System.Text.UTF8Encoding]::new($false)); uv run --frozen --directory engine cosmic-ray baseline $cfg; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --frozen --directory engine cosmic-ray init $cfg $db; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --frozen --directory engine cosmic-ray exec $cfg $db; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --frozen --directory engine cr-report $db; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --frozen --directory engine cr-rate --fail-over 10 $db; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } } finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue } }

mutate-ui $files="":
    if ([string]::IsNullOrWhiteSpace($env:files)) { pnpm --dir apps/desktop exec stryker run } else { $mutateList = (@($env:files -split '[,\s]+' | Where-Object { $_ } | ForEach-Object { ($_ -replace '^[.][/\\]', '') -replace '^apps[/\\]desktop[/\\]', '' -replace '\\', '/' })) -join ','; pnpm --dir apps/desktop exec stryker run --mutate $mutateList }

mutate-rust:
    cargo mutants --manifest-path apps/desktop/src-tauri/Cargo.toml -- --locked
