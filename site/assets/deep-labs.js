/**
 * FUSE Academic Research Portal — Deep Interactive Labs (ES2022)
 * 1. Extended B-Cubed (B³) vs. Pairwise Cluster Topology Comparator (#b3-lab)
 * 2. Bundled Splink 5 Benchmark Catalog & Schema Inspector (#benchmark-explorer)
 * 3. Multi-Format Citation Studio (#citation-studio)
 */

const SVG_NS = "http://www.w3.org/2000/svg";
const OKABE_ITO = [
  "#0072B2",
  "#E69F00",
  "#009E73",
  "#CC79A7",
  "#56B4E9",
  "#D55E00",
  "#0F766E",
  "#475569",
];

function fBeta(p, r, beta) {
  if (p <= 0 || r <= 0) return 0;
  const b2 = beta * beta;
  const denom = b2 * p + r;
  return denom > 0 ? ((1 + b2) * p * r) / denom : 0;
}

function fmt3(x) {
  return Number.isFinite(x) ? x.toFixed(3) : "0.000";
}

function fmtSigned3(x) {
  if (!Number.isFinite(x)) return "+0.000";
  const prefix = x >= -1e-9 ? "+" : "";
  return `${prefix}${(Math.abs(x) < 1e-9 ? 0 : x).toFixed(3)}`;
}

/* ==========================================================================
 * 1. Extended B-Cubed (B³) vs. Pairwise Cluster Topology Lab
 * ========================================================================== */

function buildHairballRecords(k) {
  const rows = [
    { id: "r1", truth: "T1", pred: "P1" },
    { id: "r2", truth: "T1", pred: "P1" },
    { id: "r3", truth: "T2", pred: "P2" },
    { id: "r4", truth: "T2", pred: "P2" },
    { id: "r5", truth: "T3", pred: "P3" },
    { id: "r6", truth: "T3", pred: "P3" },
    { id: "r7", truth: "T4", pred: "P4" },
    { id: "r8", truth: "T4", pred: "P4" },
  ];
  const count = Math.max(1, Math.min(12, Number(k) || 8));
  for (let i = 0; i < count; i += 1) {
    rows.push({
      id: `r${9 + i}`,
      truth: `T${5 + i}`,
      pred: "P5",
    });
  }
  return rows;
}

const B3_PRESETS = {
  hairball: {
    build: (k) => buildHairballRecords(k),
    summary: (k, pw, b3) =>
      `Bridge over-merge hairball: Chaining ${k} singleton${k === 1 ? "" : "s"} into component P5 generates ${(k * (k - 1)) / 2} false-positive pairs alongside 4 true pairs—pulling Pairwise F₁ to ${fmt3(pw.f1)} while Extended B³ F₁ (${fmt3(b3.f1)}) weights each record equally (1/N).`,
  },
  clean: {
    build: () => [
      { id: "r1", truth: "T1", pred: "P1" },
      { id: "r2", truth: "T1", pred: "P1" },
      { id: "r3", truth: "T1", pred: "P1" },
      { id: "r4", truth: "T2", pred: "P2" },
      { id: "r5", truth: "T2", pred: "P2" },
      { id: "r6", truth: "T2", pred: "P2" },
      { id: "r7", truth: "T3", pred: "P3" },
      { id: "r8", truth: "T3", pred: "P3" },
      { id: "r9", truth: "T4", pred: "P4" },
      { id: "r10", truth: "T4", pred: "P4" },
      { id: "r11", truth: "T5", pred: "P5" },
      { id: "r12", truth: "T6", pred: "P6" },
    ],
    summary: (_k, pw, b3) =>
      `Clean partition equilibrium: Every predicted component is pure and complete. Both Pairwise F₁ (${fmt3(pw.f1)}) and Extended B³ F₁ (${fmt3(b3.f1)}) attain 1.000 across multi-record clusters and isolated singletons.`,
  },
  undersplit: {
    build: () => [
      { id: "r1", truth: "T1", pred: "P1" },
      { id: "r2", truth: "T1", pred: "P1" },
      { id: "r3", truth: "T1", pred: "P1" },
      { id: "r4", truth: "T1", pred: "P1" },
      { id: "r5", truth: "T1", pred: "P2" },
      { id: "r6", truth: "T1", pred: "P2" },
      { id: "r7", truth: "T1", pred: "P2" },
      { id: "r8", truth: "T1", pred: "P2" },
      { id: "r9", truth: "T2", pred: "P3" },
      { id: "r10", truth: "T2", pred: "P3" },
      { id: "r11", truth: "T3", pred: "P4" },
      { id: "r12", truth: "T3", pred: "P4" },
      { id: "r13", truth: "T4", pred: "P5" },
      { id: "r14", truth: "T4", pred: "P5" },
      { id: "r15", truth: "T5", pred: "P6" },
      { id: "r16", truth: "T5", pred: "P6" },
    ],
    summary: (_k, pw, b3) =>
      `Large-entity under-split fragmentation: Splitting 8-record entity T1 into two 4-record halves forfeits 4 × 4 = 16 pairs, dropping Pairwise Recall to ${fmt3(pw.r)} (F₁ ${fmt3(pw.f1)}) even though all 4 smaller entities are intact; B³ Recall (${fmt3(b3.r)}, F₁ ${fmt3(b3.f1)}) captures exact 50% cluster completeness on T1.`,
  },
  singleton_skew: {
    build: () => [
      { id: "r1", truth: "T1", pred: "P1" },
      { id: "r2", truth: "T2", pred: "P1" },
      { id: "r3", truth: "T3", pred: "P3" },
      { id: "r4", truth: "T4", pred: "P4" },
      { id: "r5", truth: "T5", pred: "P5" },
      { id: "r6", truth: "T6", pred: "P6" },
      { id: "r7", truth: "T7", pred: "P7" },
      { id: "r8", truth: "T8", pred: "P8" },
      { id: "r9", truth: "T9", pred: "P9" },
      { id: "r10", truth: "T10", pred: "P10" },
      { id: "r11", truth: "T11", pred: "P11" },
      { id: "r12", truth: "T12", pred: "P12" },
      { id: "r13", truth: "T13", pred: "P13a" },
      { id: "r14", truth: "T13", pred: "P13b" },
      { id: "r15", truth: "T14", pred: "P14" },
      { id: "r16", truth: "T14", pred: "P14" },
    ],
    summary: (_k, pw, b3) =>
      `Singleton-heavy skew: 10 isolated singletons are resolved without error, while 1 pair is over-merged and 1 pair is split. Pairwise ignores degree-0 singletons entirely (F₁ ${fmt3(pw.f1)}), whereas Extended B³ (${fmt3(b3.f1)}) credits accurate non-linking on isolated records.`,
  },
};

function computePairwiseMetrics(records) {
  const byPred = new Map();
  const byTruth = new Map();
  for (const rec of records) {
    if (!byPred.has(rec.pred)) byPred.set(rec.pred, []);
    byPred.get(rec.pred).push(rec);
    if (!byTruth.has(rec.truth)) byTruth.set(rec.truth, []);
    byTruth.get(rec.truth).push(rec);
  }

  let tp = 0;
  let fp = 0;
  for (const group of byPred.values()) {
    for (let i = 0; i < group.length; i += 1) {
      for (let j = i + 1; j < group.length; j += 1) {
        if (group[i].truth === group[j].truth) tp += 1;
        else fp += 1;
      }
    }
  }

  let totalTrue = 0;
  for (const group of byTruth.values()) {
    totalTrue += (group.length * (group.length - 1)) / 2;
  }
  const fn = Math.max(0, totalTrue - tp);
  const predPairs = tp + fp;
  const p = predPairs === 0 ? 1.0 : tp / predPairs;
  const r = totalTrue === 0 ? 1.0 : tp / totalTrue;

  return {
    tp,
    fp,
    fn,
    predPairs,
    totalTrue,
    p,
    r,
    f1: fBeta(p, r, 1.0),
    f05: fBeta(p, r, 0.5),
    f2: fBeta(p, r, 2.0),
  };
}

function computeBCubedMetrics(records) {
  const n = records.length;
  if (n === 0) {
    return { p: 0, r: 0, f1: 0, f05: 0, f2: 0, cells: [], predCount: 0, truthCount: 0 };
  }
  const pc = new Map();
  const tc = new Map();
  const ic = new Map();

  for (const rec of records) {
    pc.set(rec.pred, (pc.get(rec.pred) || 0) + 1);
    tc.set(rec.truth, (tc.get(rec.truth) || 0) + 1);
    const key = `${rec.pred}\u0000${rec.truth}`;
    ic.set(key, (ic.get(key) || 0) + 1);
  }

  let sumP = 0;
  let sumR = 0;
  const cells = [];
  for (const [key, isz] of ic.entries()) {
    const sep = key.indexOf("\u0000");
    const pred = key.slice(0, sep);
    const truth = key.slice(sep + 1);
    const ps = pc.get(pred) || 1;
    const ts = tc.get(truth) || 1;
    const pContrib = (isz * isz) / ps;
    const rContrib = (isz * isz) / ts;
    sumP += pContrib;
    sumR += rContrib;
    cells.push({ pred, truth, isz, ps, ts, pContrib, rContrib });
  }

  const p = sumP / n;
  const r = sumR / n;
  return {
    p,
    r,
    f1: fBeta(p, r, 1.0),
    f05: fBeta(p, r, 0.5),
    f2: fBeta(p, r, 2.0),
    cells,
    predCount: pc.size,
    truthCount: tc.size,
  };
}

function serializeRecords(records) {
  return records.map((r) => `${r.id}, ${r.truth}, ${r.pred}`).join("\n");
}

function parseCustomRecords(raw) {
  const lines = raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#"));
  if (lines.length === 0) {
    return { ok: false, error: "Add at least one 'record, truth, pred' line." };
  }
  const seen = new Set();
  const records = [];
  for (let idx = 0; idx < lines.length; idx += 1) {
    const parts = lines[idx].split(/[\s,;|]+/).filter(Boolean);
    if (parts.length < 3) {
      return { ok: false, error: `Line ${idx + 1}: expected 'record_id, truth_id, pred_id'.` };
    }
    const [id, truth, pred] = parts;
    if (seen.has(id)) {
      return { ok: false, error: `Line ${idx + 1}: duplicate record '${id}'. Use unique IDs.` };
    }
    seen.add(id);
    records.push({ id, truth, pred });
  }
  return { ok: true, records };
}

function svgEl(tag, attrs = {}, text = "") {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (text) el.textContent = text;
  return el;
}

function renderTopologySvg(svg, records) {
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const matchStroke = isDark ? "#60A5FA" : "#1D4ED8";
  const bridgeStroke = isDark ? "#FB923C" : "#C2410C";
  const boxStrokeClean = isDark ? "#475569" : "#64748B";
  const nodeFill = isDark ? "#0B1220" : "#FFFFFF";
  const nodeTextFill = isDark ? "#E5E7EB" : "#0F172A";

  const truthOrder = [];
  const truthSeen = new Set();
  const byPred = new Map();
  for (const rec of records) {
    if (!truthSeen.has(rec.truth)) {
      truthSeen.add(rec.truth);
      truthOrder.push(rec.truth);
    }
    if (!byPred.has(rec.pred)) byPred.set(rec.pred, []);
    byPred.get(rec.pred).push(rec);
  }
  const truthColor = new Map(
    truthOrder.map((t, i) => [t, OKABE_ITO[i % OKABE_ITO.length]])
  );

  const clusters = Array.from(byPred.entries());
  const cols = clusters.length <= 4 ? 2 : 3;
  const padX = 12;
  const padY = 12;
  const gapX = 12;
  const gapY = 12;
  const boxW = Math.floor((560 - padX * 2 - gapX * (cols - 1)) / cols);

  const rowsMeta = [];
  for (let r = 0; r < clusters.length; r += cols) {
    const slice = clusters.slice(r, r + cols);
    const maxNodes = Math.max(...slice.map(([, g]) => g.length));
    const nodeRows = Math.max(1, Math.ceil(maxNodes / 3));
    const boxH = 38 + nodeRows * 38;
    rowsMeta.push({ slice, boxH });
  }

  let curY = padY;
  for (const row of rowsMeta) {
    row.slice.forEach(([predId, members], colIdx) => {
      const x = padX + colIdx * (boxW + gapX);
      const y = curY;
      const distinctTruths = new Set(members.map((m) => m.truth));
      const impure = distinctTruths.size > 1;

      svg.appendChild(
        svgEl("rect", {
          x,
          y,
          width: boxW,
          height: row.boxH,
          rx: 7,
          fill: impure ? "rgba(194, 65, 12, 0.08)" : "rgba(15, 118, 110, 0.06)",
          stroke: impure ? bridgeStroke : boxStrokeClean,
          "stroke-width": 1.5,
          ...(impure ? { "stroke-dasharray": "4 3" } : {}),
        })
      );

      svg.appendChild(
        svgEl(
          "text",
          {
            x: x + 9,
            y: y + 18,
            fill: "currentColor",
            "font-size": "11",
            "font-weight": "600",
            "font-family": "JetBrains Mono, monospace",
          },
          `${predId} (n=${members.length})`
        )
      );

      const coords = members.map((m, idx) => {
        const subCol = idx % 3;
        const subRow = Math.floor(idx / 3);
        const colsInRow = Math.min(3, members.length - subRow * 3);
        const stepX = boxW / (colsInRow + 1);
        return {
          rec: m,
          cx: x + stepX * (subCol + 1),
          cy: y + 44 + subRow * 36,
        };
      });

      for (let i = 0; i < coords.length; i += 1) {
        for (let j = i + 1; j < coords.length; j += 1) {
          const sameTruth = coords[i].rec.truth === coords[j].rec.truth;
          if (!sameTruth && j !== i + 1) continue;
          svg.appendChild(
            svgEl("line", {
              x1: coords[i].cx,
              y1: coords[i].cy,
              x2: coords[j].cx,
              y2: coords[j].cy,
              stroke: sameTruth ? matchStroke : bridgeStroke,
              "stroke-width": sameTruth ? 1.8 : 1.6,
              ...(sameTruth ? {} : { "stroke-dasharray": "4 3" }),
            })
          );
        }
      }

      for (const pt of coords) {
        const color = truthColor.get(pt.rec.truth) || "#0F766E";
        svg.appendChild(
          svgEl("rect", {
            x: pt.cx - 23,
            y: pt.cy - 11,
            width: 46,
            height: 22,
            rx: 5,
            fill: nodeFill,
            stroke: color,
            "stroke-width": 1.6,
          })
        );
        svg.appendChild(
          svgEl(
            "text",
            {
              x: pt.cx,
              y: pt.cy + 3.5,
              "text-anchor": "middle",
              fill: nodeTextFill,
              "font-size": "9.5",
              "font-weight": "600",
              "font-family": "JetBrains Mono, monospace",
            },
            `${pt.rec.id}:${pt.rec.truth}`
          )
        );
      }
    });
    curY += row.boxH + gapY;
  }

  const totalH = Math.max(180, curY + 4);
  svg.setAttribute("viewBox", `0 0 560 ${totalH}`);
}

function renderMetricCellWithBar(el, value) {
  if (!el) return;
  while (el.firstChild) el.removeChild(el.firstChild);
  const track = document.createElement("span");
  track.className = "b3-meter-bar";
  track.setAttribute("aria-hidden", "true");
  const fill = document.createElement("span");
  fill.className = "b3-meter-fill";
  fill.style.width = `${Math.max(0, Math.min(100, value * 100)).toFixed(1)}%`;
  track.appendChild(fill);
  el.appendChild(track);
  el.appendChild(document.createTextNode(fmt3(value)));
}

function initB3Lab() {
  const root = document.getElementById("b3-lab");
  if (!root) return;

  const presetBtns = Array.from(root.querySelectorAll("[data-b3-preset]"));
  const slider = document.getElementById("b3-chain-slider");
  const sliderVal = document.getElementById("b3-chain-value");
  const customInput = document.getElementById("b3-custom-input");
  const parseStatus = document.getElementById("b3-parse-status");
  const nodeSummary = document.getElementById("b3-node-summary");
  const diagText = document.getElementById("b3-diagnostic-text");
  const svg = document.getElementById("b3-topology-svg");
  const contBody = document.getElementById("b3-contingency-body");

  let activePreset = "hairball";
  let lastRecords = [];

  function updateDisplay(records, customMode = false) {
    lastRecords = records;
    const pw = computePairwiseMetrics(records);
    const b3 = computeBCubedMetrics(records);

    renderMetricCellWithBar(document.getElementById("pw-p"), pw.p);
    renderMetricCellWithBar(document.getElementById("b3-p"), b3.p);
    document.getElementById("delta-p").textContent = fmtSigned3(b3.p - pw.p);

    renderMetricCellWithBar(document.getElementById("pw-r"), pw.r);
    renderMetricCellWithBar(document.getElementById("b3-r"), b3.r);
    document.getElementById("delta-r").textContent = fmtSigned3(b3.r - pw.r);

    renderMetricCellWithBar(document.getElementById("pw-f1"), pw.f1);
    renderMetricCellWithBar(document.getElementById("b3-f1"), b3.f1);
    document.getElementById("delta-f1").textContent = fmtSigned3(b3.f1 - pw.f1);

    renderMetricCellWithBar(document.getElementById("pw-f05"), pw.f05);
    renderMetricCellWithBar(document.getElementById("b3-f05"), b3.f05);
    document.getElementById("delta-f05").textContent = fmtSigned3(b3.f05 - pw.f05);

    renderMetricCellWithBar(document.getElementById("pw-f2"), pw.f2);
    renderMetricCellWithBar(document.getElementById("b3-f2"), b3.f2);
    document.getElementById("delta-f2").textContent = fmtSigned3(b3.f2 - pw.f2);

    const pwCounts = document.getElementById("pw-counts");
    if (pwCounts) {
      pwCounts.textContent = `TP ${pw.tp} · FP ${pw.fp} · FN ${pw.fn} (${pw.predPairs} pred pairs)`;
    }
    const b3Counts = document.getElementById("b3-counts");
    if (b3Counts) {
      b3Counts.textContent = `${b3.cells.length} non-empty (pred, truth) SQL cells`;
    }

    if (nodeSummary) {
      nodeSummary.textContent = `${records.length} records · ${b3.predCount} pred · ${b3.truthCount} truth`;
    }

    if (diagText) {
      const k = slider ? Number(slider.value) : 8;
      if (customMode || !B3_PRESETS[activePreset]) {
        const gap = Math.abs(b3.f1 - pw.f1);
        diagText.textContent =
          gap >= 0.1
            ? `Custom partition divergence (|ΔF₁| = ${fmt3(gap)}): Pairwise F₁ = ${fmt3(pw.f1)} weights clusters quadratically by pair count, whereas O(N) Extended B³ F₁ = ${fmt3(b3.f1)} weights all ${records.length} records uniformly.`
            : `Custom partition alignment (|ΔF₁| = ${fmt3(gap)}): Cluster sizes are balanced without skewed hairballs or large-entity splits (Pairwise F₁ = ${fmt3(pw.f1)}, Extended B³ F₁ = ${fmt3(b3.f1)}).`;
      } else {
        diagText.textContent = B3_PRESETS[activePreset].summary(k, pw, b3);
      }
    }

    if (svg) renderTopologySvg(svg, records);

    if (contBody) {
      while (contBody.firstChild) contBody.removeChild(contBody.firstChild);
      for (const cell of b3.cells) {
        const tr = document.createElement("tr");
        for (const val of [
          cell.pred,
          cell.truth,
          String(cell.isz),
          String(cell.ps),
          String(cell.ts),
          fmt3(cell.pContrib),
          fmt3(cell.rContrib),
        ]) {
          const td = document.createElement("td");
          td.textContent = val;
          tr.appendChild(td);
        }
        contBody.appendChild(tr);
      }
    }
  }

  function applyPreset(name) {
    activePreset = name;
    for (const btn of presetBtns) {
      btn.setAttribute("aria-pressed", String(btn.dataset.b3Preset === name));
    }
    if (slider) {
      slider.disabled = name !== "hairball";
    }
    const k = slider ? Number(slider.value) : 8;
    const records = B3_PRESETS[name].build(k);
    if (customInput) customInput.value = serializeRecords(records);
    if (parseStatus) parseStatus.textContent = "Valid partition";
    updateDisplay(records, false);
  }

  for (const btn of presetBtns) {
    btn.addEventListener("click", () => {
      const target = btn.dataset.b3Preset;
      if (target && B3_PRESETS[target]) applyPreset(target);
    });
  }

  if (slider) {
    slider.addEventListener("input", () => {
      if (sliderVal) sliderVal.textContent = slider.value;
      applyPreset("hairball");
    });
  }

  if (customInput) {
    customInput.addEventListener("input", () => {
      const parsed = parseCustomRecords(customInput.value);
      if (!parsed.ok) {
        if (parseStatus) parseStatus.textContent = parsed.error;
        return;
      }
      for (const btn of presetBtns) btn.setAttribute("aria-pressed", "false");
      if (parseStatus) parseStatus.textContent = "Valid custom partition";
      updateDisplay(parsed.records, true);
    });
  }

  const themeObserver = new MutationObserver(() => {
    if (svg && lastRecords.length > 0) {
      renderTopologySvg(svg, lastRecords);
    }
  });
  themeObserver.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });

  applyPreset("hairball");
}

/* ==========================================================================
 * 2. Bundled Splink 5 Benchmark Dataset Explorer
 * ========================================================================== */

const BENCHMARK_CATALOG = {
  fake_1000: {
    id: "fake_1000",
    title: "fake_1000 — Synthetic person deduplication & pairwise label calibration",
    mode: "dedupe_only",
    scale: "small",
    rows: "1,000",
    clusters: "251",
    cartesian: "499,500",
    recall: "0.700",
    bytes: "21,420 B",
    bytesSub: "Records (+9,376 B labels)",
    tags: "person name surname dob city email labels typo swap calibration",
    desc: "Canonical Splink 5 person deduplication corpus pairing 1,000 noisy demographic records (251 true entities) with 3,176 ground-truth pairwise labels for commit-time accuracy regression and 5-round active-learning oracle testing.",
    schema: [
      ["unique_id", "int64", "Primary key", "Exact join identifier; cast-aligned across SQLite labels and DuckDB"],
      ["first_name", "string", "person_name", "Trim/lower/null_if macro; name-reversal level + sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["surname", "string", "person_name", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["dob", "date32[day]", "date", "Sentinel Damerau-Levenshtein ≤ 1, ≤ 2 + within 365 days"],
      ["city", "string", "city", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.85 + TF"],
      ["email", "string", "email", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["cluster", "int64", "Ground truth", "251 non-null entity IDs validated by verify_truth_cluster_cardinality"],
    ],
    rulesSql: `-- Blocking rules (8 equi-join rules)
l."first_name" = r."first_name"
l."surname" = r."surname"
l."dob" = r."dob"
l."email" = r."email"
l."first_name" = r."surname"
substr(l."email", 1, 3) = substr(r."email", 1, 3)
substr(CAST(l."dob" AS VARCHAR), 1, 4) = substr(CAST(r."dob" AS VARCHAR), 1, 4)
substr(CAST(l."dob" AS VARCHAR), 6, 5) = substr(CAST(r."dob" AS VARCHAR), 6, 5)

-- Unsupervised EM training session blocks
l."first_name" = r."first_name" AND l."dob" = r."dob"
l."surname" = r."surname" AND l."city" = r."city"
l."email" = r."email"`,
    pins: [
      ["resources/datasets/fake_1000.parquet", "1,000", "21,420", "20531589df00060afbad67575b6fc410f70c54bb26e232150298a84dbc498bed"],
      ["resources/datasets/fake_1000_labels.parquet", "3,176", "9,376", "9aba51acf352c911c691bbe1f1ef80379e17a36df19222792301267be3660a8e"],
    ],
  },
  febrl3: {
    id: "febrl3",
    title: "febrl3 — Synthetic census deduplication with phonetic & OCR corruptions",
    mode: "dedupe_only",
    scale: "small",
    rows: "5,000",
    clusters: "2,000",
    cartesian: "12,497,500",
    recall: "0.850",
    bytes: "182,542 B",
    tags: "census ocr phonetic given_name surname suburb postcode soc_sec_id address",
    desc: "Australian demographic deduplication benchmark (5,000 rows, 2,000 true entities) modeling optical character recognition errors, phonetic substitutions, and keyboard transpositions across residential addresses and social security IDs.",
    schema: [
      ["unique_id", "int64", "Primary key", "Sequential opaque integer key (1..5,000) separated from rec_id"],
      ["rec_id", "string", "Source key", "Original FEBRL identifier (rec-<cluster>-org/dup-<i>)"],
      ["given_name", "string", "person_name", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["surname", "string", "person_name", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["date_of_birth", "string", "date", "Trim/lower/null_if macro; sentinel Damerau-Levenshtein ≤ 1, ≤ 2 + TF"],
      ["soc_sec_id", "int64", "Identifier", "Sentinel Damerau-Levenshtein ≤ 1, ≤ 2 + TF"],
      ["street_number / address_1 / address_2", "string", "address", "Trim/lower/null_if macros; exact street_number (no TF); address_1 Jaro-Winkler ≥ 0.88 + TF"],
      ["suburb / postcode / state", "string / int64", "city / postal_code", "Trim/lower/null_if on suburb & state; suburb Jaro-Winkler ≥ 0.88 + TF; postcode Damerau-Levenshtein ≤ 1"],
      ["cluster", "int64", "Ground truth", "Extracted entity ID (2,000 true clusters, 0 nulls)"],
    ],
    rulesSql: `-- Blocking rules (7 compound equi-join rules)
l."soc_sec_id" = r."soc_sec_id"
l."given_name" = r."given_name" AND l."surname" = r."surname"
l."date_of_birth" = r."date_of_birth" AND l."postcode" = r."postcode"
l."surname" = r."surname" AND l."date_of_birth" = r."date_of_birth"
l."given_name" = r."given_name" AND l."date_of_birth" = r."date_of_birth"
l."address_1" = r."address_1" AND l."suburb" = r."suburb"
l."postcode" = r."postcode" AND l."street_number" = r."street_number"

-- Unsupervised EM training session blocks
l."given_name" = r."given_name" AND l."surname" = r."surname"
l."date_of_birth" = r."date_of_birth" AND l."postcode" = r."postcode"
l."soc_sec_id" = r."soc_sec_id"`,
    pins: [
      ["resources/datasets/febrl3.parquet", "5,000", "182,542", "f106cbf3efff4dab2cf76f19e347bed0e9c9e185a44ca513727a1c3fffe5e6bc"],
    ],
  },
  febrl3_link_and_dedupe: {
    id: "febrl3_link_and_dedupe",
    title: "febrl3_link_and_dedupe — Two-source 2.5k + 2.5k joint linkage & deduplication",
    mode: "link_and_dedupe",
    scale: "small",
    rows: "5,000 (2.5k + 2.5k)",
    clusters: "2,000",
    cartesian: "12,497,500",
    recall: "0.850",
    bytes: "182,542 B",
    tags: "link_and_dedupe febrl3_a febrl3_b multisource census ocr phonetic colon uid",
    desc: "Deterministic odd/even parity partition of febrl3.parquet into febrl3_a (2,500 rows) and febrl3_b (2,500 rows), exercising joint cross-source linkage and within-source deduplication with source-prefixed cluster IDs.",
    schema: [
      ["unique_id", "int64", "Primary key", "Odd/even partitioned keys across febrl3_a and febrl3_b (colon-prefixed in clusters)"],
      ["rec_id", "string", "Source key", "Original FEBRL identifier (rec-<cluster>-org/dup-<i>)"],
      ["given_name / surname", "string", "person_name", "Trim/lower/null_if macro; sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF"],
      ["date_of_birth / soc_sec_id", "string / int64", "date / Identifier", "Sentinel Damerau-Levenshtein ≤ 1, ≤ 2 + TF"],
      ["street_number / address_1 / address_2", "string", "address", "Trim/lower/null_if macros; exact street_number (no TF); address_1 Jaro-Winkler ≥ 0.88 + TF"],
      ["suburb / postcode / state", "string / int64", "city / postal_code", "Suburb Jaro-Winkler ≥ 0.88 + TF; postcode Damerau-Levenshtein ≤ 1; normalized state"],
      ["cluster", "int64", "Ground truth", "2,000 true entities spanning intra-source and cross-source duplicates"],
    ],
    rulesSql: `-- Joint link_and_dedupe equi-join blocking rules (7 rules)
l."soc_sec_id" = r."soc_sec_id"
l."given_name" = r."given_name" AND l."surname" = r."surname"
l."date_of_birth" = r."date_of_birth" AND l."postcode" = r."postcode"
l."surname" = r."surname" AND l."date_of_birth" = r."date_of_birth"
l."given_name" = r."given_name" AND l."date_of_birth" = r."date_of_birth"
l."address_1" = r."address_1" AND l."suburb" = r."suburb"
l."postcode" = r."postcode" AND l."street_number" = r."street_number"`,
    pins: [
      ["resources/datasets/febrl3.parquet", "5,000 (split 2.5k + 2.5k)", "182,542", "f106cbf3efff4dab2cf76f19e347bed0e9c9e185a44ca513727a1c3fffe5e6bc"],
    ],
  },
  febrl4: {
    id: "febrl4",
    title: "febrl4 — Two-source 5,000 × 5,000 bipartite record linkage (febrl4a + febrl4b)",
    mode: "link_only",
    scale: "small",
    rows: "10,000 (5k + 5k)",
    clusters: "5,000",
    cartesian: "25,000,000",
    recall: "0.850",
    bytes: "437,860 B",
    tags: "link_only bipartite febrl4a febrl4b one_to_one_clustering shuffled unique_id street_number",
    desc: "Two-source 1:1 record linkage benchmark pairing 5,000 origin records (febrl4a) against 5,000 degraded target records (febrl4b) with Random(42) shuffled destination IDs, validating multi-source composite keys and 1:1 assignment.",
    schema: [
      ["unique_id", "int64", "Primary key", "1..5,000 sequential in febrl4a; Random(42) permuted in febrl4b"],
      ["rec_id", "string", "Source key", "FEBRL record provenance key across files A and B"],
      ["given_name / surname", "string", "person_name", "Sentinel Jaro-Winkler ≥ 0.92, 0.80 + TF adjustments"],
      ["date_of_birth", "string", "date", "Sentinel Damerau-Levenshtein ≤ 1, ≤ 2"],
      ["soc_sec_id", "int64", "Identifier", "Sentinel Damerau-Levenshtein ≤ 1, ≤ 2"],
      ["street_number / address_1 / address_2", "string", "address", "Exact street_number (used in blocking + comparison); address_1 Jaro-Winkler ≥ 0.88 + TF; unmapped address_2"],
      ["suburb / postcode / state", "string / int64", "city / postal_code", "Suburb Jaro-Winkler ≥ 0.88 + TF; postcode Damerau-Levenshtein ≤ 1; normalized state"],
      ["cluster", "int64", "Ground truth", "5,000 true 1:1 cross-dataset pairs across febrl4a and febrl4b"],
    ],
    rulesSql: `-- Link-only cross-source equi-join blocking rules (7 rules)
l."soc_sec_id" = r."soc_sec_id"
l."given_name" = r."given_name" AND l."surname" = r."surname"
l."date_of_birth" = r."date_of_birth" AND l."postcode" = r."postcode"
l."surname" = r."surname" AND l."date_of_birth" = r."date_of_birth"
l."given_name" = r."given_name" AND l."date_of_birth" = r."date_of_birth"
l."address_1" = r."address_1" AND l."suburb" = r."suburb"
l."postcode" = r."postcode" AND l."street_number" = r."street_number"`,
    pins: [
      ["resources/datasets/febrl4a.parquet", "5,000", "202,778", "347540997404e5a2b20af2149e9be54742e352d4a2d4a1af4aeb0282390304f9"],
      ["resources/datasets/febrl4b.parquet", "5,000", "235,082", "450e4b869d503749ff99cd6ad3a9fa9f57adaf091f03f431429fcd1326e59d0f"],
    ],
  },
  historical_50k: {
    id: "historical_50k",
    title: "historical_50k — 19th-century UK parish & census longitudinal deduplication",
    mode: "dedupe_only",
    scale: "large",
    rows: "50,578",
    clusters: "5,156",
    cartesian: "1,279,041,753",
    recall: "0.500",
    bytes: "1,323,863 B",
    tags: "historical census parish occupation birth_place postcode_fake skew nicknames 50k",
    desc: "Scale and block-skew stress test over 50,578 Victorian UK census records (1.28 billion Cartesian pairs), exercising @distinct_values dictionary pushdown, 1D slice blocking, 200k reservoir sampling, and historical given-name abbreviations.",
    schema: [
      ["unique_id / __raw_rec_id", "int64 / string", "Primary & source key", "Opaque sequential key 1..50,578; original parish identifier preserved in __raw_rec_id"],
      ["first_name / surname", "string", "person_name", "Dictionary-pushed normalization; sentinel Jaro-Winkler ≥ 0.90, 0.80 + TF"],
      ["full_name / first_and_surname", "string", "Auxiliary text", "Concatenated display name fields retained in Parquet for inspection"],
      ["dob", "string", "date", "VARCHAR date: Damerau-Levenshtein ≤ 1, birth year, and month-day levels"],
      ["birth_place", "string", "city", "Dictionary-pushed normalization; Jaro-Winkler ≥ 0.88 + TF"],
      ["postcode_fake", "string", "postal_code", "Outward (4-char) and inward (3-char) postcode levels"],
      ["occupation / gender", "string", "categorical", "Exact match on occupation (+TF) and gender (TF disabled)"],
      ["cluster", "string", "Ground truth", "5,156 longitudinal household/individual entity trajectories"],
    ],
    rulesSql: `-- 13 high-selectivity compound blocking rules (pruning 1.28B pairs by > 99.8%)
l."first_name" = r."first_name" AND l."surname" = r."surname"
substr(l."postcode_fake", 1, 4) = substr(r."postcode_fake", 1, 4) AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)
l."birth_place" = r."birth_place" AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)
l."surname" = r."surname" AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)
l."first_name" = r."first_name" AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)
l."postcode_fake" = r."postcode_fake"
l."surname" = r."surname" AND l."birth_place" = r."birth_place"
l."first_name" = r."first_name" AND l."birth_place" = r."birth_place"
l."surname" = r."surname" AND substr(l."dob", 6, 5) = substr(r."dob", 6, 5)
l."surname" = r."surname" AND right(l."postcode_fake", 3) = right(r."postcode_fake", 3)
l."dob" = r."dob" AND l."occupation" = r."occupation"
substr(l."first_name", 1, 3) = substr(r."first_name", 1, 3) AND substr(l."surname", 1, 3) = substr(r."surname", 1, 3) AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)
substr(l."first_name", 1, 3) = substr(r."first_name", 1, 3) AND substr(l."surname", 1, 3) = substr(r."surname", 1, 3) AND l."birth_place" = r."birth_place"`,
    pins: [
      ["resources/datasets/historical_50k.parquet", "50,578", "1,323,863", "95f3b020f678fb186acb80fd229da97c21db6c1886ac0c839fa9ecf1e27794ab"],
    ],
  },
  transactions_origin_destination: {
    id: "transactions_origin_destination",
    title: "transactions_origin_destination — 45k × 45k financial settlement linkage",
    mode: "link_only",
    scale: "large",
    rows: "90,652 (45.3k × 2)",
    clusters: "45,326",
    cartesian: "2,054,446,276",
    recall: "0.250",
    bytes: "1,823,250 B",
    tags: "financial transactions memo amount transaction_date settlement lag link_only",
    desc: "Non-person financial entity linkage across 45,326 origin wires and 45,326 destination settlements (2.05 billion Cartesian pairs) featuring 1–14 day settlement delays, FX/intermediary fee drift, and truncated free-text payment memos.",
    schema: [
      ["unique_id", "int64", "Primary key", "Origin IDs 0..45,325; destination IDs Random(42) permuted in 100,000..145,325"],
      ["memo", "string", "free_text", "Payer-token regex match, 10-char prefix, Jaro-Winkler ≥ 0.85, 6-char prefix"],
      ["transaction_date", "date32[day]", "date", "Same day, 1–2 day lag, 3–5 day lag, and 6–14 day settlement window levels"],
      ["amount", "double", "numeric", "Relative tolerance bands: ≤ 2%, ≤ 5%, and ≤ 12% of GREATEST(|amount_l|, 1.0)"],
      ["cluster", "int64", "Ground truth", "45,326 true 1:1 wire-to-settlement pairs"],
    ],
    rulesSql: `-- Temporal-window & prefix equi-join blocking rules (6 rules)
l."amount" = r."amount"
l."memo" = r."memo"
substr(l."memo", 1, 6) = substr(r."memo", 1, 6) AND date_trunc('month', l."transaction_date") = date_trunc('month', r."transaction_date")
substr(l."memo", 1, 4) = substr(r."memo", 1, 4) AND date_trunc('week', l."transaction_date") = date_trunc('week', r."transaction_date")
substr(l."memo", 1, 4) = substr(r."memo", 1, 4) AND (r."transaction_date" + INTERVAL 1 DAY) = l."transaction_date"
substr(l."memo", 1, 4) = substr(r."memo", 1, 4) AND (r."transaction_date" + INTERVAL 2 DAY) = l."transaction_date"`,
    pins: [
      ["resources/datasets/transactions_origin.parquet", "45,326", "888,759", "cd20af0c6f19cededf204d027f68dc11dd47b99c880a67ccb62d7126ef2ed679"],
      ["resources/datasets/transactions_destination.parquet", "45,326", "934,491", "750674af20a582a1b4f48c12345f7467dd14423d537d992caecf544992ff0cee"],
    ],
  },
};

function initBenchmarkExplorer() {
  const root = document.getElementById("benchmark-explorer");
  if (!root) return;

  const modeFilter = document.getElementById("bench-mode-filter");
  const scaleFilter = document.getElementById("bench-scale-filter");
  const searchInput = document.getElementById("bench-search-input");
  const resetBtn = document.getElementById("bench-reset-btn");
  const emptyState = document.getElementById("bench-empty-state");
  const detailPanel = document.getElementById("bench-detail-panel");
  const selectBtns = Array.from(root.querySelectorAll("[data-bench-id]"));

  let activeId = "fake_1000";

  function renderDataset(id) {
    const item = BENCHMARK_CATALOG[id];
    if (!item) return;
    activeId = id;

    for (const btn of selectBtns) {
      btn.setAttribute("aria-pressed", String(btn.dataset.benchId === id));
    }

    document.getElementById("bench-detail-title").textContent = item.title;
    document.getElementById("bench-detail-mode").textContent = item.mode;
    document.getElementById("bench-detail-desc").textContent = item.desc;
    document.getElementById("bench-kpi-rows").textContent = item.rows;
    document.getElementById("bench-kpi-clusters").textContent = item.clusters;
    document.getElementById("bench-kpi-cartesian").textContent = item.cartesian;
    document.getElementById("bench-kpi-recall").textContent = item.recall;
    document.getElementById("bench-kpi-bytes").textContent = item.bytes;
    const bytesSubEl = document.getElementById("bench-kpi-bytes-sub");
    if (bytesSubEl) bytesSubEl.textContent = item.bytesSub || "ZSTD compressed disk size";
    document.getElementById("bench-rules-sql").textContent = item.rulesSql;

    const schemaBody = document.getElementById("bench-schema-tbody");
    if (schemaBody) {
      while (schemaBody.firstChild) schemaBody.removeChild(schemaBody.firstChild);
      for (const [col, dtype, role, treatment] of item.schema) {
        const tr = document.createElement("tr");
        const cells = [
          { text: col, code: true },
          { text: dtype, code: true },
          { text: role, code: role.includes("_") },
          { text: treatment, code: false },
        ];
        for (const c of cells) {
          const td = document.createElement("td");
          if (c.code) {
            const code = document.createElement("code");
            code.textContent = c.text;
            td.appendChild(code);
          } else {
            td.textContent = c.text;
          }
          tr.appendChild(td);
        }
        schemaBody.appendChild(tr);
      }
    }

    const pinsBody = document.getElementById("bench-pins-tbody");
    if (pinsBody) {
      while (pinsBody.firstChild) pinsBody.removeChild(pinsBody.firstChild);
      for (const [pathStr, rCount, bCount, sha] of item.pins) {
        const tr = document.createElement("tr");
        const tdPath = document.createElement("td");
        const codePath = document.createElement("code");
        codePath.textContent = pathStr;
        tdPath.appendChild(codePath);

        const tdRows = document.createElement("td");
        tdRows.textContent = rCount;

        const tdBytes = document.createElement("td");
        tdBytes.textContent = bCount;

        const tdSha = document.createElement("td");
        const codeSha = document.createElement("code");
        codeSha.textContent = sha;
        tdSha.appendChild(codeSha);

        tr.append(tdPath, tdRows, tdBytes, tdSha);
        pinsBody.appendChild(tr);
      }
    }
  }

  function applyFilters() {
    const mode = modeFilter ? modeFilter.value : "all";
    const scale = scaleFilter ? scaleFilter.value : "all";
    const q = (searchInput ? searchInput.value : "").trim().toLowerCase();

    const visibleIds = [];
    for (const btn of selectBtns) {
      const id = btn.dataset.benchId;
      const item = BENCHMARK_CATALOG[id];
      if (!item) continue;
      const modeOk = mode === "all" || item.mode === mode;
      const scaleOk = scale === "all" || item.scale === scale;
      const haystack = `${item.id} ${item.title} ${item.desc} ${item.tags} ${item.rulesSql}`.toLowerCase();
      const searchOk = !q || haystack.includes(q);
      const show = modeOk && scaleOk && searchOk;
      btn.hidden = !show;
      if (show) visibleIds.push(id);
    }

    if (visibleIds.length === 0) {
      if (emptyState) emptyState.hidden = false;
      if (detailPanel) detailPanel.hidden = true;
      return;
    }

    if (emptyState) emptyState.hidden = true;
    if (detailPanel) detailPanel.hidden = false;
    if (!visibleIds.includes(activeId)) {
      renderDataset(visibleIds[0]);
    }
  }

  for (const btn of selectBtns) {
    btn.addEventListener("click", () => {
      const id = btn.dataset.benchId;
      if (id && BENCHMARK_CATALOG[id]) renderDataset(id);
    });
  }

  if (modeFilter) modeFilter.addEventListener("change", applyFilters);
  if (scaleFilter) scaleFilter.addEventListener("change", applyFilters);
  if (searchInput) searchInput.addEventListener("input", applyFilters);
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      if (modeFilter) modeFilter.value = "all";
      if (scaleFilter) scaleFilter.value = "all";
      if (searchInput) searchInput.value = "";
      applyFilters();
    });
  }

  renderDataset("fake_1000");
}

/* ==========================================================================
 * 3. Multi-Format Citation Studio
 * ========================================================================== */

const CITATION_FORMATS = {
  bibtex: {
    heading: "BibTeX · @software{agub2026fuse}",
    body: `@software{agub2026fuse,
  author  = {Agub, Reijel C.},
  title   = {{FUSE: Offline Desktop Entity-Resolution Workbench}},
  version = {0.1.0},
  year    = {2026},
  license = {GPL-3.0-or-later},
  url     = {https://github.com/KingSSIBAL/FUSE},
  note    = {Research portal: https://kingssibal.github.io/FUSE/}
}`,
  },
  apa: {
    heading: "APA 7th edition · Reference list entry",
    body: `Agub, R. C. (2026). FUSE: Offline Desktop Entity-Resolution Workbench (Version 0.1.0) [Computer software]. GitHub. https://github.com/KingSSIBAL/FUSE`,
  },
  ieee: {
    heading: "IEEE · Numbered software reference",
    body: `[1] R. C. Agub, "FUSE: Offline Desktop Entity-Resolution Workbench," Version 0.1.0, 2026. [Online]. Available: https://github.com/KingSSIBAL/FUSE`,
  },
  acm: {
    heading: "ACM · Association for Computing Machinery reference format",
    body: `Reijel C. Agub. 2026. FUSE: Offline Desktop Entity-Resolution Workbench (v0.1.0). Retrieved from https://github.com/KingSSIBAL/FUSE`,
  },
  mla: {
    heading: "MLA 9th edition · Works cited entry",
    body: `Agub, Reijel C. FUSE: Offline Desktop Entity-Resolution Workbench. Version 0.1.0, GitHub, 2026, https://github.com/KingSSIBAL/FUSE.`,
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
version: "0.1.0"
date-released: "2026-11-27"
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

function bootDeepLabs() {
  initB3Lab();
  initBenchmarkExplorer();
  initCitationStudio();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", bootDeepLabs, { once: true });
} else {
  bootDeepLabs();
}
