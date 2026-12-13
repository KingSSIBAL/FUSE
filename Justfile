set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command"]

default: check

fast: py-fast drift ui-fast rust-fast

check: py drift ui rust

audit:
    cargo deny --manifest-path apps/desktop/src-tauri/Cargo.toml --locked check --hide-inclusion-graph advisories licenses bans sources
    uv run --frozen --directory engine pip-audit --local --desc off
    pnpm audit --prod --audit-level=high

e2e:
    pnpm --dir apps/desktop build
    uv run --frozen --directory engine pytest tests/integration -m "lowmem or accuracy" --tb=short -q
    $env:VITE_PREVIEW = "1"; pnpm --dir apps/desktop test:e2e

e2e-tauri:
    powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File tools/run_e2e_tauri.ps1 -RequireDriver

verify-formal:
    uv run --directory engine --with z3-solver --with scipy --with mpmath --with sympy --with networkx python ../tools/verify_math_formal.py

py-lint:
    uv run --frozen --directory engine python -c "import concurrent.futures, shutil, subprocess, sys; cmds = [('ruff check', [shutil.which('ruff') or 'ruff', 'check', '.', '../tools', '../packaging']), ('ruff format', [shutil.which('ruff') or 'ruff', 'format', '--check', '.', '../tools', '../packaging']), ('ruff private-imports', [shutil.which('ruff') or 'ruff', 'check', 'tests', '--config', 'ruff-private-imports.toml']), ('mypy', [shutil.which('mypy') or 'mypy', 'src', 'tests', '../tools', '../packaging']), ('lint-imports', [shutil.which('lint-imports') or 'lint-imports']), ('deptry', [shutil.which('deptry') or 'deptry', 'src']), ('vulture', [shutil.which('vulture') or 'vulture', 'src', '../tools']), ('splink-compat', [sys.executable, '../tools/check_splink_compat.py']), ('academic-site', [sys.executable, '../tools/check_academic_site.py'])]; ex = concurrent.futures.ThreadPoolExecutor(max_workers=len(cmds)); res = list(ex.map(lambda nc: (nc[0], subprocess.run(nc[1], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')), cmds)); ex.shutdown(wait=True); [print(f'[FAIL] {n} (rc={r.returncode})' + chr(10) + r.stdout.rstrip()) if r.returncode else print(f'[PASS] {n}') for n, r in res]; sys.exit(1 if any(r.returncode for _, r in res) else 0)"

py-fast: py-lint
    uv run --frozen --directory engine pytest -n auto --maxprocesses=6 --dist=loadscope tests/unit -m "not cold_start" --tb=short -q
    uv run --frozen --directory engine pytest tests/unit -m "cold_start" --tb=short -q

py: py-lint
    # Run cold-start timing test serially so xdist worker contention doesn't skew <1.8s boot check
    uv run --frozen --directory engine pytest -n auto --maxprocesses=6 --dist=loadscope tests/unit tests/integration -m "not lowmem and not accuracy and not contract and not cold_start" --cov=fused_engine --cov-branch --tb=short -q
    uv run --frozen --directory engine pytest tests/unit -m "cold_start" --cov=fused_engine --cov-branch --cov-append --cov-fail-under=90 --tb=short -q
    uv run --frozen --directory engine pytest -n auto --maxprocesses=4 --dist=loadscope tests/contract -m "contract" --tb=short -q

drift:
    uv run --frozen --directory engine python ../tools/check_drift.py

ui-fast:
    node -e 'const {spawn}=require(`child_process`);const sh=process.platform===`win32`;const lint=process.env.FUSE_ESLINT_UNCACHED===`1`?`lint:uncached`:`lint`;const jobs=[[`typecheck`,[`typecheck`]],[lint,[lint]],[`knip`,[`exec`,`knip`]]];Promise.all(jobs.map(([name,args])=>new Promise((resolve)=>{const out=[];const p=spawn(sh?`cmd.exe`:`pnpm`,sh?[`/d`,`/s`,`/c`,`pnpm.cmd`,`--dir`,`apps/desktop`,...args]:[`--dir`,`apps/desktop`,...args]);p.stdout.on(`data`,(d)=>out.push(d));p.stderr.on(`data`,(d)=>out.push(d));p.on(`error`,(e)=>resolve({name,code:1,out:String(e)}));p.on(`close`,(c)=>resolve({name,code:c??1,out:Buffer.concat(out).toString(`utf8`)}))}))).then((res)=>{let fail=0;for(const r of res){console.log((r.code?`[FAIL] `:`[PASS] `)+r.name);if(r.code&&r.out)console.log(r.out.trimEnd());if(r.code)fail=1}process.exit(fail)})'

ui: ui-fast
    pnpm --dir apps/desktop run test:coverage
    pnpm --dir apps/desktop exec vitest run --config e2e-tauri/vitest.config.ts
    pnpm --dir apps/desktop build
    node -e 'const fs=require(`fs`),cp=require(`child_process`);const cands=process.platform===`win32`?[`engine/.venv/Scripts/python.exe`,`python`]:[`engine/.venv/bin/python`,`python3`,`python`];const py=cands.find((p)=>p.includes(`/`)?fs.existsSync(p):cp.spawnSync(p,[`--version`]).status===0);if(!py){console.error(`python not found`);process.exit(1)}process.exit(cp.spawnSync(py,[`tools/check_drift.py`,`--bundle-only`],{stdio:`inherit`}).status??1)'

_rust-static:
    cargo fmt --manifest-path apps/desktop/src-tauri/Cargo.toml --check
    cargo fetch --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --target x86_64-pc-windows-msvc
    cargo deny --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --offline check --hide-inclusion-graph licenses bans
    cargo machete apps/desktop/src-tauri

_with-rust-dist +$steps:
    $hadDist = Test-Path "apps/desktop/dist"; \
    if (-not $hadDist) { powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/swarm_worktree.ps1 -Slice rust; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }; \
    $isStub = (-not $hadDist) -and (-not (Test-Path "apps/desktop/dist/assets")); \
    try { \
        foreach ($s in $env:steps.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries)) { \
            if ($s -eq 'clippy') { cargo clippy --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --all-targets --features ts-export -- -D warnings } \
            elseif ($s -eq 'test') { cargo test --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --features ts-export } \
            elseif ($s -eq 'llvm-cov') { if (Get-Command cargo-nextest -ErrorAction SilentlyContinue) { cargo llvm-cov nextest --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --all-targets --features ts-export --fail-under-lines 90 } else { cargo llvm-cov --manifest-path apps/desktop/src-tauri/Cargo.toml --locked --all-targets --features ts-export --fail-under-lines 90 } }; \
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } \
        } \
    } finally { if ($isStub) { Remove-Item -Recurse -Force "apps/desktop/dist" -ErrorAction SilentlyContinue } }

rust-fast: _rust-static (_with-rust-dist "clippy")

rust-cov: (_with-rust-dist "llvm-cov")

rust-ci: _rust-static (_with-rust-dist "clippy llvm-cov")

verify-rust: (_with-rust-dist "clippy test")

rust: _rust-static verify-rust

verify-py +$paths:
    $items = @($env:paths.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries) | ForEach-Object { \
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
            elseif (Test-Path -LiteralPath (Join-Path $unitDir 'test_ci_gate_scripts.py')) { $pytestTargets.Add('tests/unit/test_ci_gate_scripts.py') } \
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

verify-ui +$paths:
    $items = @($env:paths.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries) | ForEach-Object { ($_ -replace '^[.][/\\]', '') -replace '^apps[/\\]desktop[/\\]', '' -replace '\\', '/' }); pnpm --dir apps/desktop typecheck; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; pnpm --dir apps/desktop exec eslint @items --max-warnings=0 --no-warn-ignored; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; pnpm --dir apps/desktop exec vitest related --run --passWithNoTests @items; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

[unix]
mutate $modules="comparisons,blocking,normalize,cluster,review,splink_layer" $test="" $workers="4" $diff="" $shard="":
    pwsh -NoLogo -NoProfile -File tools/run_mutation.ps1

[windows]
mutate $modules="comparisons,blocking,normalize,cluster,review,splink_layer" $test="" $workers="4" $diff="" $shard="":
    powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File tools/run_mutation.ps1; exit $LASTEXITCODE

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
        $extraTokens = if (-not [string]::IsNullOrWhiteSpace($rawExtra)) { @($rawExtra.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries)) } else { @() }; \
        $argsList = @("mutants", "--manifest-path", "apps/desktop/src-tauri/Cargo.toml"); \
        if ($extraTokens -notcontains "--in-place") { $argsList += @("-j", "$wJobs") }; \
        if (-not [string]::IsNullOrWhiteSpace($rawDiff)) { \
            if (-not $rawDiff.Contains('..') -and (Test-Path -LiteralPath $rawDiff -PathType Leaf)) { $argsList += @("--in-diff", (Resolve-Path -LiteralPath $rawDiff).Path) } else { \
                if ($rawDiff -cnotmatch '^[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*(?:\.\.\.?[A-Za-z0-9_](?:[A-Za-z0-9_/~^@:-]|\.(?!\.))*)?$') { Write-Error "Invalid diff ref or path: $rawDiff"; exit 1 }; \
                $tmpDiff = Join-Path $env:TEMP ("mutants-" + [guid]::NewGuid().ToString("N").Substring(0, 8) + ".diff"); \
                $diffLines = & git diff $rawDiff; if ($LASTEXITCODE -ne 0) { Write-Error "git diff failed for ref: $rawDiff"; exit 1 }; \
                [System.IO.File]::WriteAllLines($tmpDiff, @($diffLines), [System.Text.UTF8Encoding]::new($false)); \
                $argsList += @("--in-diff", $tmpDiff) \
            } \
        }; \
        if ($extraTokens.Count -gt 0) { $argsList += $extraTokens }; \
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
