/**
 * FUSE Academic Research Portal — Multi-Format Citation Studio (#citation-studio)
 */

const CITATION_FORMATS = {
  bibtex: {
    heading: "BibTeX · @software{agub2026fuse}",
    body: `@software{agub2026fuse,
  author  = {Agub, Reijel C.},
  title   = {{FUSE: Offline Desktop Entity-Resolution Workbench}},
  version = {0.5.0},
  year    = {2026},
  license = {GPL-3.0-or-later},
  url     = {https://github.com/KingSSIBAL/FUSE},
  note    = {Research portal: https://kingssibal.github.io/FUSE/}
}`,
  },
  apa: {
    heading: "APA 7th edition · Reference list entry",
    body: `Agub, R. C. (2026). FUSE: Offline Desktop Entity-Resolution Workbench (Version 0.5.0) [Computer software]. GitHub. https://github.com/KingSSIBAL/FUSE`,
  },
  ieee: {
    heading: "IEEE · Numbered software reference",
    body: `[1] R. C. Agub, "FUSE: Offline Desktop Entity-Resolution Workbench," Version 0.5.0, 2026. [Online]. Available: https://github.com/KingSSIBAL/FUSE`,
  },
  acm: {
    heading: "ACM · Association for Computing Machinery reference format",
    body: `Reijel C. Agub. 2026. FUSE: Offline Desktop Entity-Resolution Workbench (v0.5.0). Retrieved from https://github.com/KingSSIBAL/FUSE`,
  },
  mla: {
    heading: "MLA 9th edition · Works cited entry",
    body: `Agub, Reijel C. FUSE: Offline Desktop Entity-Resolution Workbench. Version 0.5.0, GitHub, 2026, https://github.com/KingSSIBAL/FUSE.`,
  },
  cff: {
    heading: "Citation File Format · CITATION.cff (v1.2.0)",
    body: `cff-version: 1.2.0
title: "FUSE: Offline Desktop Entity-Resolution Workbench"
message: "If you use FUSE in your research or record-linkage workflows, please cite it using the metadata from this file."
type: software
authors:
  - family-names: "Agub"
    given-names: "Reijel C."
    alias: "KingSSIBAL"
version: "0.5.0"
date-released: "2026-12-07"
license: "GPL-3.0-or-later"
repository-code: "https://github.com/KingSSIBAL/FUSE"
url: "https://kingssibal.github.io/FUSE/"
abstract: "An offline Windows x64 desktop workbench for probabilistic entity resolution, out-of-core graph clustering, and human-in-the-loop active-learning clerical review built on Tauri 2, FastAPI, Splink 5.0.0, and DuckDB 1.5.6."
keywords:
  - "entity resolution"
  - "record linkage"
  - "deduplication"
  - "fellegi-sunter"
  - "active learning"
  - "splink"
  - "duckdb"
  - "b-cubed"
  - "offline desktop"`,
  },
};

function initCitationStudio() {
  const root = document.getElementById("citation-studio");
  if (!root) return;

  const tabs = Array.from(root.querySelectorAll('[role="tab"][data-cite-format]'));
  const output = document.getElementById("citation-output");
  const label = document.getElementById("citation-format-label");
  const panel = document.getElementById("citation-panel");

  function selectFormat(fmt, focusTab = false) {
    const spec = CITATION_FORMATS[fmt];
    if (!spec) return;
    for (const tab of tabs) {
      const active = tab.dataset.citeFormat === fmt;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      if (active) {
        if (panel && tab.id) panel.setAttribute("aria-labelledby", tab.id);
        if (focusTab) tab.focus();
      }
    }
    if (label) label.textContent = spec.heading;
    if (output) output.textContent = spec.body;
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => {
      const fmt = tab.dataset.citeFormat;
      if (fmt) selectFormat(fmt, false);
    });

    tab.addEventListener("keydown", (event) => {
      let nextIdx = -1;
      if (event.key === "ArrowRight") nextIdx = (index + 1) % tabs.length;
      else if (event.key === "ArrowLeft") nextIdx = (index - 1 + tabs.length) % tabs.length;
      else if (event.key === "Home") nextIdx = 0;
      else if (event.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx >= 0) {
        event.preventDefault();
        const nextFmt = tabs[nextIdx].dataset.citeFormat;
        if (nextFmt) selectFormat(nextFmt, true);
      }
    });
  });

  selectFormat("bibtex", false);
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initCitationStudio, { once: true });
} else {
  initCitationStudio();
}
