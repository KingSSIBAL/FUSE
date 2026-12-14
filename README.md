# FUSE

**FUSE** is an offline Windows x64 desktop workbench for probabilistic record linkage, deduplication, and human-in-the-loop active learning. Built on **Tauri 2**, **React 18 / Mantine v7**, **FastAPI**, **Splink 5**, and **DuckDB**, it guides users from raw CSV/XLSX/Parquet files through normalization, blocking, comparison modeling, active-learning review, graph clustering, and auditable entity export.

## System Requirements

- **OS:** Windows 10 / 11 x64
- **Memory & Disk:**
  - `8 GB` RAM minimum (`4 GB` RAM out-of-core disk spill supported on a best-effort basis)
  - `16 GB` RAM + `40 GB` free disk recommended for `10M`-row workloads
- **WebView2:** Uses the Windows OS Evergreen WebView2 runtime by default, with optional offline Fixed-Version `WebView2/` drop-in folder or `FUSE_WEBVIEW2_DIR` support for Windows 10 LTSC and air-gapped systems.

## Quickstart

```powershell
# 1. Install Python engine & desktop UI dependencies
uv sync --directory engine
pnpm install

# 2. (Optional) Regenerate bundled offline Splink 5 dataset presets and curated seed libraries
#    (already tracked in resources/datasets/*.parquet and resources/libraries/seed/*.csv)
uv run --directory engine python ../tools/build_datasets.py

# 3. Run full static & test verification gate
uv run --directory engine just -f ../Justfile check
# (or: pwsh -File scripts/ci_local.ps1)

# 4. Build the portable Windows x64 distribution (.zip)
pwsh -File tools/build_portable.ps1
```

## Documentation

| File | Scope |
| :--- | :--- |
| [**User Manual (`docs/manual/`)**](docs/manual/README.md) | Stage-by-stage guide covering Ingest & Macros, Blocking & Meta-Blocking, EM Training, Clerical Review & LTT Calibration, Clustering & Export, and Reproducibility |
| [**Tutorial: `fake_1000` Deduplication**](docs/tutorials/fake_1000.md) | End-to-end single-table deduplication and FD-MPD golden-record survivorship walkthrough |
| [**Tutorial: `febrl4` Linkage & Incremental**](docs/tutorials/febrl4.md) | End-to-end 2-source `link_only` linkage, LTT 3-zone calibration, incremental batching, and tombstones |
| [**Troubleshooting Guide**](docs/troubleshooting.md) | Windows SmartScreen, LTSC offline WebView2, antivirus false positives, `.fuse.lock`, 4 GB RAM spill, read-only `Program Files`, `portable.flag`, and diagnostics |
| [**Architecture & Stability Policy**](ARCHITECTURE.md) | Tauri 2 / FastAPI / DuckDB / Splink 5 architecture, `/api/v1` OpenAPI & `.fuse` `1.0.0` stability guarantees, `R = 10,000` Monte Carlo summary, and 4-pillar formal verification certificate |
| [**Monte Carlo Verification (`R = 10,000`)**](docs/perf/math_mc_10k.json) | Raw machine-readable `R = 10,000` Monte Carlo verification output across all 7 mathematical suites |
| [**Formal Math Certificate (4 Pillars, 21/21)**](docs/perf/math_formal_cert.json) | Machine-readable Z3 SMT, exact enumeration/minimax, SymPy KKT, and `mpmath`/`scipy`/`networkx` oracle certificate (`just verify-formal`) |
| [**Contributing Guide**](CONTRIBUTING.md) | Development setup, verification gates (`just check`), and PR checklist |
| [**Code of Conduct**](CODE_OF_CONDUCT.md) | Community participation standards |
| [**Academic Paper & Methodology**](https://kingssibal.github.io/FUSE/) | Research companion, Fellegi–Sunter & Extended B-Cubed interactive labs, and benchmark suite (`site/`) |
| [`CITATION.cff`](CITATION.cff) | Machine-readable software citation metadata (`CFF 1.2.0`) |
| [`LICENSE`](LICENSE) | GNU General Public License v3.0 or later (`GPL-3.0-or-later`) |
| [`SECURITY.md`](SECURITY.md) | Offline desktop security model and private vulnerability reporting policy |
| [`docs/licenses.md`](docs/licenses.md) | Third-party licenses and cryptographic supply-chain inventory |

## Code Signing Policy

Free code signing provided by SignPath.io, certificate by SignPath Foundation. SignPath Foundation HSM cutover is scheduled for ~`2026-12-29`; pre-cutover `v0.9.x` builds are unsigned previews.

- **Official Releases:** Signed Windows binaries are published exclusively on [GitHub Releases](https://github.com/KingSSIBAL/FUSE/releases).
- **Isolated CI Provenance:** Builds and signing requests originate exclusively from the isolated [`.github/workflows/release.yml`](.github/workflows/release.yml) workflow on tagged commits reachable from `main` or `release/*`, paired with SLSA Build L2 provenance and CycloneDX SBOM attestations.
- **HSM Key Custody:** The private signing key is generated and stored solely inside SignPath Foundation's managed Hardware Security Module (HSM) and is never exported to developer machines or CI runners.
- **Team Roles & MFA:** Committer, Reviewer, and Approver roles are enforced with multi-factor authentication (MFA) for maintainer Reijel C. Agub (`@KingSSIBAL`).
- **Privacy & Zero Telemetry:** FUSE is strictly offline-first with zero telemetry, zero analytics, zero auto-updaters, and zero non-loopback network egress (`NFR-S1`); binaries do not transfer personal data to external servers.

See [`SECURITY.md`](SECURITY.md#verifying-releases) for checksum, Authenticode, and attestation verification commands.

## Methodological Attribution

FUSE implements the classical Fellegi–Sunter probabilistic record linkage framework (Newcombe et al., 1959; Fellegi & Sunter, 1969; Good, 1950; Winkler, 1990) executed via Splink 5 (Linacre et al., 2022) on DuckDB (Raasveldt & Mühleisen, 2019). Its extended statistical and graph pipelines incorporate ARCS/CBS meta-blocking (Papadakis et al., 2014, 2016), OASIS active-inference sampling (Marchant & Rubinstein, 2017; Vitter, 1985), Horvitz–Thompson and survey-weighted confidence bounds (Horvitz & Thompson, 1952; Woodruff, 1971; Korn & Graubard, 1998; Wendell & Schmee, 1996; Manski, 1990), Confident Learning, Beta calibration, and weighted Learn-Then-Test calibration (Northcutt et al., 2021; Kull et al., 2017; Angelopoulos et al., 2025; Waudby-Smith & Ramdas, 2024), Leiden CPM correlation clustering and $k$-truss topology checks (Traag et al., 2011, 2019; Wang & Cheng, 2012), Extended B-Cubed evaluation (Bagga & Baldwin, 1998; Amigó et al., 2009), Sequential E-C2ST drift monitoring (Pandeva et al., 2024; Cappé & Moulines, 2009), and FD-consistent survivorship with Barnard–Rubin multiple imputation pooling (Bohannon et al., 2005; Rubin, 1987; Barnard & Rubin, 1999). Full APA 7th edition references are maintained in [`docs/manual/06-reproducibility-and-references.md`](docs/manual/06-reproducibility-and-references.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Author & License

Created by **Reijel C. Agub**.

FUSE is licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [`LICENSE`](LICENSE).
