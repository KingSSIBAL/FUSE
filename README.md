# FUSE

**FUSE** is an offline Windows x64 desktop workbench for probabilistic record linkage, deduplication, and human-in-the-loop active learning. Built on **Tauri 2**, **React / Mantine v7**, **FastAPI**, **Splink 5**, and **DuckDB**, it guides users from raw CSV/XLSX/Parquet files through normalization, blocking, comparison modeling, active-learning review, and auditable entity export.

## System Requirements

- **OS:** Windows 10 / 11 x64
- **Memory & Disk:**
  - `8 GB` RAM minimum
  - `16 GB` RAM + `40 GB` free disk recommended for `10M`-row workloads
  - `4 GB` RAM out-of-core disk spill is supported on a best-effort basis
- **WebView2:** Uses the Windows OS Evergreen WebView2 runtime by default, with an optional `WebView2/` drop-in folder for air-gapped systems.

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
| [**Academic Paper & Methodology**](https://kingssibal.github.io/FUSE/) | Research companion, Fellegi-Sunter & Extended B-Cubed interactive labs, and benchmark suite (`site/`) |
| [`CITATION.cff`](CITATION.cff) | Machine-readable software citation metadata (`CFF 1.2.0`) |
| [`LICENSE`](LICENSE) | GNU General Public License v3.0 or later (`GPL-3.0-or-later`) |
| [`SECURITY.md`](SECURITY.md) | Offline desktop security model and private vulnerability reporting policy |
| [`docs/licenses.md`](docs/licenses.md) | Third-party licenses and cryptographic supply-chain inventory |

## Author & License

Created by **Reijel C. Agub**.

FUSE is licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [`LICENSE`](LICENSE).
