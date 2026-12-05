/**
 * FUSE Academic Research Portal — Extended B-Cubed (B³) vs. Pairwise Cluster Topology Comparator (#b3-lab)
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

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initB3Lab, { once: true });
} else {
  initB3Lab();
}
