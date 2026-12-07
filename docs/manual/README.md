# FUSE User Manual

**FUSE** is an offline Windows x64 desktop workbench for probabilistic record linkage, deduplication, human-in-the-loop active learning, graph clustering, and auditable entity export. Every computation runs locally on DuckDB (Raasveldt & Mühleisen, 2019), Splink 5 (Linacre et al., 2022), `igraph` (Csárdi & Nepusz, 2006), SQLite WAL, and Tauri 2 without external network calls.

## Pipeline Stages

FUSE organizes entity resolution into **Stage 0** (workspaces) plus **4 sequential pipeline stages** accessible from the left sidebar or global keyboard shortcuts:

| Stage | Shortcut | Purpose | Chapter |
| :--- | :--- | :--- | :--- |
| **Stage 0: Projects** | `Ctrl+0` / `Alt+0` | Create/open `.fuse` workspaces, load bundled presets, set `link_mode` & `seed`, inspect Hardware Governor | [Reproducibility & Seed Contract](06-reproducibility-and-references.md) |
| **Stage 1: Ingest** | `Ctrl+1` / `Alt+1` | Import CSV/XLSX/Parquet, map columns, profile data quality, build normalization macros & synonym libraries | [01. Ingest, Profiling & Macros](01-ingest-and-macros.md) |
| **Stage 2: Matching** | `Ctrl+2` / `Alt+2` | Define SQL/array blocking rules, configure ARCS/CBS meta-blocking, edit comparison levels, train Fellegi–Sunter parameters & score pairs | [02. Blocking & Meta-Blocking](02-blocking-and-metablocking.md)<br>[03. Comparisons & EM Training](03-comparisons-and-training.md) |
| **Stage 3: Review** | `Ctrl+3` / `Alt+3` | Adjudicate uncertain pairs in blind Focus Mode, apply Dirichlet `m`-shrinkage, certify LTT 3-zone thresholds, run 4-band stratified holdout & OASIS active inference | [04. Clerical Review & Calibration](04-review-and-calibration.md) |
| **Stage 4: Outputs** | `Ctrl+4` / `Alt+4` | Cluster entities (CC, Leiden CPM, 1:1 Bipartite), inspect $k$-truss / Lanczos Fiedler hairballs, ingest incremental batches & tombstones, export FD-MPD golden records & MI tables | [05. Clustering, Incremental & Export](05-clustering-incremental-and-export.md) |

## Global Navigation & Shell Controls

- **Command Palette:** `Ctrl+K` searches across stages, sub-tabs, presets, and Focus Mode toggles.
- **Save Configuration:** `Ctrl+S` persists workspace settings to `project.sqlite` (`meta.draft_config_json`).
- **Job Drawer:** `Ctrl+J` opens or closes the live background job progress drawer (`Cancel All` / `Clear Failed`).
- **Help & Shortcuts:** `F1` opens the current screen guide; `?` opens the keyboard shortcuts reference; `Esc` closes open dialogs/drawers (or exits Focus Mode when no modal is open).
- **Staleness Banner:** When an upstream change (e.g., editing macros, blocking rules, or comparison levels) invalidates downstream artifacts, FUSE displays a non-blocking staleness banner with a 1-click navigation link to re-run the affected stage.

## Further Reading

- [Worked Tutorial: `fake_1000` Deduplication & FD-MPD Survivorship](../tutorials/fake_1000.md)
- [Worked Tutorial: `febrl4` Two-Source Linkage, LTT & Incremental Tombstones](../tutorials/febrl4.md)
- [Troubleshooting Guide (Windows SmartScreen, LTSC WebView2, `.fuse.lock`, 4 GB Spill, `portable.flag`)](../troubleshooting.md)
- [Architecture, `/api/v1` Stability & `.fuse` `1.0.0` Format Guarantees](../../ARCHITECTURE.md)
