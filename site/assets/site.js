/**
 * FUSE Academic Research Portal — Shared Client Module & Fellegi-Sunter Lab
 * Zero external dependencies · Offline-first · WCAG 2.2 AA accessible
 */

const THEME_STORAGE_KEY = 'fuse_academic_theme';
const PROB_EPSILON = 1e-6;
const PRIOR_EPSILON = 1e-9;

const ICON_SUN = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>`;
const ICON_MOON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>`;
const ICON_CHECK = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>`;
const ICON_X = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>`;

function getLiveAnnouncer() {
  let region = document.getElementById('site-live-announcer');
  if (!region) {
    region = document.createElement('div');
    region.id = 'site-live-announcer';
    region.className = 'sr-only';
    region.setAttribute('aria-live', 'polite');
    region.setAttribute('aria-atomic', 'true');
    document.body.appendChild(region);
  }
  return region;
}

export function announcePolite(message) {
  const region = getLiveAnnouncer();
  region.textContent = '';
  window.requestAnimationFrame(() => {
    region.textContent = message;
  });
}

/* --------------------------------------------------------------------------
   1. Theme Switcher (localStorage + prefers-color-scheme fallback)
   -------------------------------------------------------------------------- */

function readStoredTheme() {
  try {
    const val = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (val === 'light' || val === 'dark') return val;
  } catch {
    /* localStorage disabled in strict sandbox */
  }
  return null;
}

function writeStoredTheme(theme) {
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch {
    /* ignore storage errors */
  }
}

function resolveInitialTheme() {
  const stored = readStoredTheme();
  if (stored) return stored;
  if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
    return 'dark';
  }
  return 'light';
}

function applyTheme(theme) {
  const normalized = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', normalized);
  document.documentElement.style.colorScheme = normalized;

  const toggleBtn = document.getElementById('theme-toggle');
  if (toggleBtn) {
    const isDark = normalized === 'dark';
    toggleBtn.setAttribute('aria-pressed', String(isDark));
    toggleBtn.setAttribute(
      'aria-label',
      isDark ? 'Switch to light color theme' : 'Switch to dark color theme'
    );
    toggleBtn.innerHTML = isDark
      ? `${ICON_SUN}<span>Light</span>`
      : `${ICON_MOON}<span>Dark</span>`;
  }

  document.dispatchEvent(new CustomEvent('fuse:themechange', { detail: { theme: normalized } }));
}

function initThemeSwitcher() {
  applyTheme(resolveInitialTheme());

  const toggleBtn = document.getElementById('theme-toggle');
  if (toggleBtn) {
    toggleBtn.addEventListener('click', () => {
      const current = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
      const next = current === 'dark' ? 'light' : 'dark';
      writeStoredTheme(next);
      applyTheme(next);
      announcePolite(`Switched to ${next} color theme`);
    });
  }

  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    mq.addEventListener('change', (e) => {
      if (!readStoredTheme()) {
        applyTheme(e.matches ? 'dark' : 'light');
      }
    });
  }
}

/* --------------------------------------------------------------------------
   2. Copy & Download Utilities (Delegated for Static + Dynamic Controls)
   -------------------------------------------------------------------------- */

const copyTimers = new WeakMap();
const copyOriginalChildren = new WeakMap();

function createCheckIcon() {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  for (const [k, v] of [['viewBox', '0 0 24 24'], ['fill', 'none'], ['stroke', 'currentColor'], ['stroke-width', '1.5'], ['stroke-linecap', 'round'], ['stroke-linejoin', 'round'], ['aria-hidden', 'true']]) {
    svg.setAttribute(k, v);
  }
  const path = document.createElementNS(ns, 'path');
  path.setAttribute('d', 'M20 6 9 17l-5-5');
  svg.appendChild(path);
  return svg;
}

async function writeTextToClipboard(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      /* fall through to textarea fallback */
    }
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand('copy');
  } catch {
    ok = false;
  }
  document.body.removeChild(ta);
  return ok;
}

function resolveTargetText(selector) {
  if (!selector) return '';
  const el = document.querySelector(selector);
  if (!el) return '';
  if ('value' in el && typeof el.value === 'string') return el.value.trim();
  return (el.textContent || '').trim();
}

function initCopyAndDownloadHandlers() {
  document.addEventListener('click', async (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (!target) return;

    const copyBtn = target.closest('[data-copy-target], [data-copy-text]');
    if (copyBtn instanceof HTMLElement) {
      const directText = copyBtn.getAttribute('data-copy-text');
      const targetSel = copyBtn.getAttribute('data-copy-target');
      const payload = directText !== null ? directText : resolveTargetText(targetSel);
      if (!payload) return;

      const ok = await writeTextToClipboard(payload);
      if (!ok) {
        announcePolite('Unable to copy to clipboard');
        return;
      }

      if (!copyOriginalChildren.has(copyBtn)) copyOriginalChildren.set(copyBtn, Array.from(copyBtn.childNodes));
      const existingTimer = copyTimers.get(copyBtn);
      if (existingTimer) window.clearTimeout(existingTimer);

      const copiedLabel = document.createElement('span');
      copiedLabel.textContent = 'Copied';
      copyBtn.classList.add('is-copied');
      copyBtn.replaceChildren(createCheckIcon(), copiedLabel);
      announcePolite('Copied to clipboard');

      const timerId = window.setTimeout(() => {
        const orig = copyOriginalChildren.get(copyBtn);
        if (orig) {
          copyBtn.replaceChildren(...orig);
          copyOriginalChildren.delete(copyBtn);
        }
        copyBtn.classList.remove('is-copied');
        copyTimers.delete(copyBtn);
      }, 1800);
      copyTimers.set(copyBtn, timerId);
      return;
    }

    const downloadBtn = target.closest('[data-download-target][data-download-name]');
    if (downloadBtn instanceof HTMLElement) {
      const targetSel = downloadBtn.getAttribute('data-download-target');
      const fileName = downloadBtn.getAttribute('data-download-name') || 'fuse-citation.txt';
      const content = resolveTargetText(targetSel);
      if (!content) return;

      const mime = fileName.endsWith('.cff') || fileName.endsWith('.yml')
        ? 'text/yaml;charset=utf-8'
        : fileName.endsWith('.bib')
          ? 'application/x-bibtex;charset=utf-8'
          : 'text/plain;charset=utf-8';

      const blob = new Blob([`${content}\n`], { type: mime });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = fileName;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      announcePolite(`Downloaded ${fileName}`);
    }
  });
}

/* --------------------------------------------------------------------------
   3. Automatic TOC Rail Active Section Highlighting (IntersectionObserver)
   -------------------------------------------------------------------------- */

function initTocSpy() {
  const tocLinks = Array.from(document.querySelectorAll('.toc-rail a[href^="#"]'));
  if (tocLinks.length === 0 || !('IntersectionObserver' in window)) return;

  const entries = tocLinks
    .map((link) => {
      const hash = link.getAttribute('href') || '';
      const id = hash.slice(1);
      const section = id ? document.getElementById(id) : null;
      return section ? { link, section, id } : null;
    })
    .filter(Boolean);

  if (entries.length === 0) return;

  let activeId = entries[0].id;

  const setActive = (id) => {
    activeId = id;
    for (const item of entries) {
      const isCurrent = item.id === id;
      item.link.classList.toggle('is-active', isCurrent);
      if (isCurrent) {
        item.link.setAttribute('aria-current', 'location');
      } else {
        item.link.removeAttribute('aria-current');
      }
    }
  };

  setActive(activeId);

  const visibleIds = new Set();
  const observer = new IntersectionObserver(
    (observed) => {
      for (const obs of observed) {
        if (obs.isIntersecting) {
          visibleIds.add(obs.target.id);
        } else {
          visibleIds.delete(obs.target.id);
        }
      }
      const firstVisible = entries.find((item) => visibleIds.has(item.id));
      if (firstVisible) {
        setActive(firstVisible.id);
      }
    },
    {
      rootMargin: '-88px 0px -62% 0px',
      threshold: [0, 0.2, 0.6],
    }
  );

  for (const item of entries) {
    observer.observe(item.section);
  }
}

/* --------------------------------------------------------------------------
   4. Interactive Fellegi-Sunter & Dirichlet-Multinomial Shrinkage Lab (#fs-lab)
   -------------------------------------------------------------------------- */

function clamp(val, lo, hi) {
  return Math.min(hi, Math.max(lo, val));
}

function formatSigned(val, decimals = 2) {
  const fixed = Math.abs(val).toFixed(decimals);
  if (Math.abs(val) < 0.0005) return `0.${'0'.repeat(decimals)}`;
  return val > 0 ? `+${fixed}` : `-${fixed}`;
}

const FS_PRESETS = {
  collapse_guard: {
    label: 'Sparse round-1 guard (N+ = 3, typo on DOB)',
    priorLog10: -2.7, // lambda ~ 0.0020
    threshold: 2.4,
    alpha0: 20,
    nPos: 3,
    fields: [
      { id: 'given_name', name: 'given_name', state: 'agree', m0: 0.92, u: 0.008, nMatch: 3 },
      { id: 'surname', name: 'surname', state: 'agree', m0: 0.95, u: 0.002, nMatch: 3 },
      { id: 'dob', name: 'dob', state: 'disagree', m0: 0.89, u: 0.003, nMatch: 3 },
      { id: 'postcode', name: 'postcode', state: 'agree', m0: 0.84, u: 0.012, nMatch: 2 },
    ],
  },
  demographic_match: {
    label: 'Strong demographic agreement (N+ = 12)',
    priorLog10: -3.0, // lambda = 0.0010
    threshold: 2.4,
    alpha0: 20,
    nPos: 12,
    fields: [
      { id: 'given_name', name: 'given_name', state: 'agree', m0: 0.91, u: 0.007, nMatch: 11 },
      { id: 'surname', name: 'surname', state: 'agree', m0: 0.94, u: 0.0015, nMatch: 11 },
      { id: 'dob', name: 'dob', state: 'agree', m0: 0.90, u: 0.0027, nMatch: 10 },
      { id: 'postcode', name: 'postcode', state: 'null', m0: 0.82, u: 0.015, nMatch: 9 },
    ],
  },
  boundary_uncertain: {
    label: 'Active-learning boundary pair (W near +2.4)',
    priorLog10: -2.85, // lambda ~ 0.0014
    threshold: 2.4,
    alpha0: 20,
    nPos: 10,
    fields: [
      { id: 'given_name', name: 'given_name', state: 'agree', m0: 0.88, u: 0.014, nMatch: 8 },
      { id: 'surname', name: 'surname', state: 'agree', m0: 0.93, u: 0.004, nMatch: 9 },
      { id: 'dob', name: 'dob', state: 'disagree', m0: 0.86, u: 0.003, nMatch: 8 },
      { id: 'postcode', name: 'postcode', state: 'agree', m0: 0.80, u: 0.035, nMatch: 7 },
    ],
  },
  large_sample: {
    label: 'Large clerical sample (N+ = 160)',
    priorLog10: -2.7,
    threshold: 2.4,
    alpha0: 20,
    nPos: 160,
    fields: [
      { id: 'given_name', name: 'given_name', state: 'agree', m0: 0.92, u: 0.008, nMatch: 118 },
      { id: 'surname', name: 'surname', state: 'agree', m0: 0.95, u: 0.002, nMatch: 146 },
      { id: 'dob', name: 'dob', state: 'disagree', m0: 0.90, u: 0.003, nMatch: 124 },
      { id: 'postcode', name: 'postcode', state: 'agree', m0: 0.84, u: 0.012, nMatch: 104 },
    ],
  },
};

function computeFieldContribution(field, nPos, alpha0) {
  const m0Agree = clamp(field.m0, PROB_EPSILON, 1 - PROB_EPSILON);
  const uAgree = clamp(field.u, PROB_EPSILON, 1 - PROB_EPSILON);
  const nAgree = clamp(Math.round(field.nMatch), 0, nPos);

  if (field.state === 'null') {
    return {
      id: field.id,
      name: field.name,
      stateLabel: 'Null / sentinel (-100)',
      priorM: null,
      uLevel: null,
      nLevel: null,
      rawMle: null,
      shrunkM: null,
      weight: 0.0,
      mleWeight: 0.0,
      isNull: true,
    };
  }

  const isAgree = field.state === 'agree';
  const priorLevel = isAgree ? m0Agree : clamp(1 - m0Agree, PROB_EPSILON, 1 - PROB_EPSILON);
  const uLevel = isAgree ? uAgree : clamp(1 - uAgree, PROB_EPSILON, 1 - PROB_EPSILON);
  const nLevel = isAgree ? nAgree : nPos - nAgree;

  const denom = nPos + alpha0;
  const shrunkRaw = denom > 0 ? (nLevel + alpha0 * priorLevel) / denom : priorLevel;
  const shrunkM = clamp(shrunkRaw, PROB_EPSILON, 1 - PROB_EPSILON);

  const rawMleUnclamped = nPos > 0 ? nLevel / nPos : priorLevel;
  const rawMle = clamp(rawMleUnclamped, PROB_EPSILON, 1 - PROB_EPSILON);

  const weight = Math.log2(shrunkM / uLevel);
  const mleWeight = Math.log2(rawMle / uLevel);

  return {
    id: field.id,
    name: field.name,
    stateLabel: isAgree ? 'Exact / high agreement' : 'Disagreement (ELSE)',
    priorM: priorLevel,
    uLevel,
    nLevel,
    rawMle: rawMleUnclamped,
    shrunkM,
    weight,
    mleWeight,
    isNull: false,
  };
}

function renderWaterfallSvg(svgEl, steps, priorWeight, totalWeight, mleTotalWeight, threshold) {
  const width = 760;
  const rowHeight = 36;
  const topPad = 40;
  const bottomPad = 42;
  const leftLabelWidth = 156;
  const rightReadoutWidth = 92;
  const plotLeft = leftLabelWidth;
  const plotRight = width - rightReadoutWidth;
  const plotWidth = plotRight - plotLeft;

  const allValues = [0, priorWeight, totalWeight, mleTotalWeight, threshold];
  let running = 0;
  const bars = [];

  for (const step of steps) {
    const start = running;
    const end = running + step.delta;
    running = end;
    allValues.push(start, end);
    bars.push({ ...step, start, end });
  }

  const minDomain = Math.min(-14, ...allValues) - 2.0;
  const maxDomain = Math.max(14, ...allValues) + 2.0;
  const span = Math.max(1, maxDomain - minDomain);

  const xScale = (val) => plotLeft + ((val - minDomain) / span) * plotWidth;
  const totalRows = bars.length + 1; // +1 for Final Match Weight summary row
  const height = topPad + totalRows * rowHeight + bottomPad;

  svgEl.setAttribute('viewBox', `0 0 ${width} ${height}`);

  const zeroX = xScale(0);
  const threshX = xScale(threshold);
  const mleX = xScale(mleTotalWeight);
  const threshProb = 1 / (1 + Math.pow(2, -threshold));

  const ticks = [];
  const tickStep = span > 36 ? 10 : 5;
  const firstTick = Math.ceil(minDomain / tickStep) * tickStep;
  for (let t = firstTick; t <= maxDomain; t += tickStep) {
    ticks.push(t);
  }

  let out = '';

  // Gridlines & top/bottom axis labels
  for (const t of ticks) {
    const tx = xScale(t).toFixed(1);
    const isZero = t === 0;
    out += `<line x1="${tx}" y1="${topPad - 6}" x2="${tx}" y2="${height - bottomPad + 6}" stroke="${isZero ? 'var(--chart-ref)' : 'var(--chart-grid)'}" stroke-width="${isZero ? '1.4' : '1'}" />`;
    out += `<text x="${tx}" y="${height - 14}" text-anchor="middle" fill="var(--fg-subtle)" font-family="var(--font-mono)" font-size="11">${t > 0 ? `+${t}` : t}</text>`;
  }

  // Decision threshold reference line
  out += `<line x1="${threshX.toFixed(1)}" y1="${topPad - 12}" x2="${threshX.toFixed(1)}" y2="${height - bottomPad + 6}" stroke="var(--primary)" stroke-width="1.5" stroke-dasharray="5 4" />`;
  const threshAnchor = threshX > plotRight - 130 ? 'end' : threshX < plotLeft + 110 ? 'start' : 'middle';
  const threshLabelX = threshAnchor === 'end' ? threshX - 6 : threshAnchor === 'start' ? threshX + 6 : threshX;
  out += `<text x="${threshLabelX.toFixed(1)}" y="${topPad - 18}" text-anchor="${threshAnchor}" fill="var(--primary)" font-family="var(--font-mono)" font-size="11" font-weight="600">Threshold τ = ${formatSigned(threshold, 1)} (p = ${threshProb.toFixed(3)})</text>`;

  // Step waterfall bars
  bars.forEach((bar, idx) => {
    const cy = topPad + idx * rowHeight + rowHeight / 2;
    const barTop = cy - 10;
    const barH = 20;
    const x1 = xScale(Math.min(bar.start, bar.end));
    const x2 = xScale(Math.max(bar.start, bar.end));
    const w = Math.max(2, x2 - x1);

    // Connector line to next row
    if (idx < bars.length - 1) {
      const endX = xScale(bar.end).toFixed(1);
      out += `<line x1="${endX}" y1="${barTop + barH}" x2="${endX}" y2="${barTop + rowHeight}" stroke="var(--chart-ref)" stroke-width="1" stroke-dasharray="2 2" />`;
    }

    let fill = 'var(--fg-subtle)';
    if (!bar.isNull && bar.delta > 0.0005) fill = 'var(--match)';
    if (!bar.isNull && bar.delta < -0.0005) fill = 'var(--nonmatch)';

    out += `<text x="${plotLeft - 12}" y="${cy + 4}" text-anchor="end" fill="var(--fg)" font-family="${bar.mono ? 'var(--font-mono)' : 'var(--font-sans)'}" font-size="12" font-weight="500">${bar.label}</text>`;

    if (bar.isNull) {
      const nx = xScale(bar.start);
      out += `<circle cx="${nx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4" fill="var(--paper)" stroke="var(--fg-subtle)" stroke-width="1.8" />`;
    } else {
      out += `<rect x="${x1.toFixed(1)}" y="${barTop.toFixed(1)}" width="${w.toFixed(1)}" height="${barH}" rx="3" fill="${fill}" />`;
    }

    const deltaText = bar.isNull ? '0.00 (null)' : `${formatSigned(bar.delta, 2)} b`;
    out += `<text x="${plotRight + 10}" y="${cy + 4}" text-anchor="start" fill="${fill}" font-family="var(--font-mono)" font-size="11.5" font-weight="600">${deltaText}</text>`;
  });

  // Final total match weight bar (from 0 to W) + unshrunk MLE ghost marker
  const finalIdx = bars.length;
  const finalCy = topPad + finalIdx * rowHeight + rowHeight / 2 + 4;
  const sepY = topPad + finalIdx * rowHeight - 2;
  out += `<line x1="12" y1="${sepY}" x2="${width - 12}" y2="${sepY}" stroke="var(--border-strong)" stroke-width="1" />`;

  const fx1 = xScale(Math.min(0, totalWeight));
  const fx2 = xScale(Math.max(0, totalWeight));
  const fw = Math.max(3, fx2 - fx1);
  const finalColor = totalWeight >= threshold ? 'var(--match)' : 'var(--nonmatch)';

  out += `<text x="${plotLeft - 12}" y="${finalCy + 4}" text-anchor="end" fill="var(--fg)" font-family="var(--font-sans)" font-size="12.5" font-weight="700">Final weight W</text>`;
  out += `<rect x="${fx1.toFixed(1)}" y="${(finalCy - 10).toFixed(1)}" width="${fw.toFixed(1)}" height="20" rx="3" fill="${finalColor}" opacity="0.22" stroke="${finalColor}" stroke-width="1.6" />`;

  // Unshrunk MLE comparison diamond marker
  const clampedMleX = clamp(mleX, plotLeft + 4, plotRight - 4);
  out += `<polygon points="${clampedMleX.toFixed(1)},${(finalCy - 7).toFixed(1)} ${(clampedMleX + 6).toFixed(1)},${finalCy.toFixed(1)} ${clampedMleX.toFixed(1)},${(finalCy + 7).toFixed(1)} ${(clampedMleX - 6).toFixed(1)},${finalCy.toFixed(1)}" fill="var(--paper)" stroke="var(--fg)" stroke-width="1.5"><title>Unshrunk raw MLE total weight: ${formatSigned(mleTotalWeight, 2)} bits</title></polygon>`;

  out += `<text x="${plotRight + 10}" y="${finalCy + 4}" text-anchor="start" fill="${finalColor}" font-family="var(--font-mono)" font-size="12" font-weight="700">${formatSigned(totalWeight, 2)} b</text>`;

  svgEl.innerHTML = out;
}

function initFellegiSunterLab() {
  const labRoot = document.getElementById('fs-lab');
  if (!labRoot) return;

  const priorInput = document.getElementById('fs-prior-log10');
  const priorOut = document.getElementById('fs-prior-out');
  const threshInput = document.getElementById('fs-threshold');
  const threshOut = document.getElementById('fs-threshold-out');
  const alphaInput = document.getElementById('fs-alpha0');
  const alphaOut = document.getElementById('fs-alpha0-out');
  const nPosInput = document.getElementById('fs-npos');
  const nPosOut = document.getElementById('fs-npos-out');

  const kpiPrior = document.getElementById('fs-kpi-prior');
  const kpiPriorSub = document.getElementById('fs-kpi-prior-sub');
  const kpiWeight = document.getElementById('fs-kpi-weight');
  const kpiWeightSub = document.getElementById('fs-kpi-weight-sub');
  const kpiProb = document.getElementById('fs-kpi-prob');
  const kpiProbSub = document.getElementById('fs-kpi-prob-sub');
  const kpiDecision = document.getElementById('fs-kpi-decision');
  const kpiDecisionSub = document.getElementById('fs-kpi-decision-sub');

  const svgEl = document.getElementById('fs-waterfall-svg');
  const tbodyEl = document.getElementById('fs-breakdown-tbody');
  const presetBtns = Array.from(labRoot.querySelectorAll('[data-fs-preset]'));

  if (!priorInput || !threshInput || !alphaInput || !nPosInput || !svgEl || !tbodyEl) return;

  const fieldIds = ['given_name', 'surname', 'dob', 'postcode'];

  function syncNMatchMax(nPos) {
    for (const fid of fieldIds) {
      const nInput = document.getElementById(`fs-${fid}-nmatch`);
      if (nInput instanceof HTMLInputElement) {
        nInput.max = String(nPos);
        if (Number(nInput.value) > nPos) {
          nInput.value = String(nPos);
        }
      }
    }
  }

  function applyPreset(presetKey) {
    const preset = FS_PRESETS[presetKey];
    if (!preset) return;

    priorInput.value = String(preset.priorLog10);
    threshInput.value = String(preset.threshold);
    alphaInput.value = String(preset.alpha0);
    nPosInput.value = String(preset.nPos);
    syncNMatchMax(preset.nPos);

    for (const f of preset.fields) {
      const stateSel = document.getElementById(`fs-${f.id}-state`);
      const m0In = document.getElementById(`fs-${f.id}-m0`);
      const uIn = document.getElementById(`fs-${f.id}-u`);
      const nIn = document.getElementById(`fs-${f.id}-nmatch`);
      if (stateSel instanceof HTMLSelectElement) stateSel.value = f.state;
      if (m0In instanceof HTMLInputElement) m0In.value = String(f.m0);
      if (uIn instanceof HTMLInputElement) uIn.value = String(f.u);
      if (nIn instanceof HTMLInputElement) nIn.value = String(f.nMatch);
    }

    for (const btn of presetBtns) {
      const isSelected = btn.getAttribute('data-fs-preset') === presetKey;
      btn.classList.toggle('is-active', isSelected);
      btn.setAttribute('aria-pressed', String(isSelected));
    }

    recalculate();
  }

  function recalculate() {
    const priorLog10 = Number(priorInput.value);
    const lambda = clamp(Math.pow(10, priorLog10), PRIOR_EPSILON, 1 - PRIOR_EPSILON);
    const priorWeight = Math.log2(lambda / (1 - lambda));

    const threshold = Number(threshInput.value);
    const alpha0 = Number(alphaInput.value);
    const nPos = Math.max(0, Math.round(Number(nPosInput.value)));
    syncNMatchMax(nPos);

    if (priorOut) priorOut.textContent = `λ = ${lambda.toFixed(5)}`;
    if (threshOut) threshOut.textContent = `${formatSigned(threshold, 1)} bits`;
    if (alphaOut) alphaOut.textContent = `α₀ = ${alpha0.toFixed(0)}`;
    if (nPosOut) nPosOut.textContent = `N⁺ = ${nPos}`;

    const results = fieldIds.map((fid) => {
      const stateSel = document.getElementById(`fs-${fid}-state`);
      const m0In = document.getElementById(`fs-${fid}-m0`);
      const uIn = document.getElementById(`fs-${fid}-u`);
      const nIn = document.getElementById(`fs-${fid}-nmatch`);

      const state = stateSel instanceof HTMLSelectElement ? stateSel.value : 'agree';
      const m0 = m0In instanceof HTMLInputElement ? Number(m0In.value) : 0.9;
      const u = uIn instanceof HTMLInputElement ? Number(uIn.value) : 0.01;
      const nMatch = nIn instanceof HTMLInputElement ? Number(nIn.value) : 0;

      const m0Out = document.getElementById(`fs-${fid}-m0-out`);
      const uOut = document.getElementById(`fs-${fid}-u-out`);
      const nOut = document.getElementById(`fs-${fid}-nmatch-out`);
      if (m0Out) m0Out.textContent = m0.toFixed(2);
      if (uOut) uOut.textContent = u.toFixed(4);
      if (nOut) nOut.textContent = `${Math.round(nMatch)} / ${nPos}`;

      return computeFieldContribution({ id: fid, name: fid, state, m0, u, nMatch }, nPos, alpha0);
    });

    const sumFieldWeights = results.reduce((acc, r) => acc + r.weight, 0);
    const sumMleWeights = results.reduce((acc, r) => acc + r.mleWeight, 0);
    const totalWeight = priorWeight + sumFieldWeights;
    const mleTotalWeight = priorWeight + sumMleWeights;
    const posteriorProb = 1 / (1 + Math.pow(2, -totalWeight));
    const mleProb = 1 / (1 + Math.pow(2, -mleTotalWeight));

    if (kpiPrior) kpiPrior.textContent = `${formatSigned(priorWeight, 2)} bits`;
    if (kpiPriorSub) kpiPriorSub.textContent = `Prior odds λ/(1−λ) at λ = ${lambda.toFixed(5)}`;

    if (kpiWeight) kpiWeight.textContent = `${formatSigned(totalWeight, 2)} bits`;
    if (kpiWeightSub) {
      kpiWeightSub.textContent = `Unshrunk MLE W = ${formatSigned(mleTotalWeight, 2)} bits (Δ = ${formatSigned(totalWeight - mleTotalWeight, 2)})`;
    }

    if (kpiProb) kpiProb.textContent = posteriorProb.toFixed(4);
    if (kpiProbSub) kpiProbSub.textContent = `Unshrunk MLE P = ${mleProb.toFixed(4)}`;

    const isMatch = totalWeight >= threshold;
    const dist = Math.abs(totalWeight - threshold);
    if (kpiDecision) {
      kpiDecision.innerHTML = isMatch
        ? `<span class="badge-match">${ICON_CHECK}<span>Match (W ≥ τ)</span></span>`
        : `<span class="badge-nonmatch">${ICON_X}<span>Non-match (W &lt; τ)</span></span>`;
    }
    if (kpiDecisionSub) {
      const band = dist <= 2.0
        ? 'Uncertain boundary stratum (|W − τ| ≤ 2.0)'
        : dist <= 6.0
          ? 'Inside ±6.0 RESERVOIR pool band'
          : 'Outside ±6.0 active-learning pool';
      kpiDecisionSub.textContent = band;
    }

    const waterfallSteps = [
      { label: 'Prior log-odds', delta: priorWeight, isNull: false, mono: false },
      ...results.map((r) => ({
        label: r.name,
        delta: r.weight,
        isNull: r.isNull,
        mono: true,
      })),
    ];

    renderWaterfallSvg(svgEl, waterfallSteps, priorWeight, totalWeight, mleTotalWeight, threshold);

    let cumulative = priorWeight;
    let rowsHtml = `<tr>
      <td><code>prior_lambda</code></td>
      <td>Global prior odds</td>
      <td class="num">${lambda.toFixed(5)}</td>
      <td class="num">${(1 - lambda).toFixed(5)}</td>
      <td class="num">—</td>
      <td class="num">—</td>
      <td class="num">—</td>
      <td class="num">${formatSigned(priorWeight, 2)}</td>
      <td class="num">${formatSigned(cumulative, 2)}</td>
    </tr>`;

    for (const r of results) {
      cumulative += r.weight;
      if (r.isNull) {
        rowsHtml += `<tr>
          <td><code>${r.name}</code></td>
          <td><span class="badge-outline">${r.stateLabel}</span></td>
          <td class="num">—</td>
          <td class="num">—</td>
          <td class="num">—</td>
          <td class="num">—</td>
          <td class="num">—</td>
          <td class="num">0.00</td>
          <td class="num">${formatSigned(cumulative, 2)}</td>
        </tr>`;
      } else {
        const badgeCls = r.weight >= 0 ? 'badge-match' : 'badge-nonmatch';
        rowsHtml += `<tr>
          <td><code>${r.name}</code></td>
          <td><span class="${badgeCls}">${r.stateLabel}</span></td>
          <td class="num">${r.priorM.toFixed(4)}</td>
          <td class="num">${r.uLevel.toFixed(4)}</td>
          <td class="num">${r.nLevel} / ${nPos}</td>
          <td class="num">${r.rawMle.toFixed(4)}</td>
          <td class="num">${r.shrunkM.toFixed(4)}</td>
          <td class="num">${formatSigned(r.weight, 2)}</td>
          <td class="num">${formatSigned(cumulative, 2)}</td>
        </tr>`;
      }
    }

    tbodyEl.innerHTML = rowsHtml;
  }

  labRoot.addEventListener('input', (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) {
      for (const btn of presetBtns) {
        btn.classList.remove('is-active');
        btn.setAttribute('aria-pressed', 'false');
      }
      recalculate();
    }
  });

  labRoot.addEventListener('change', (e) => {
    if (e.target instanceof HTMLSelectElement) {
      recalculate();
    }
  });

  for (const btn of presetBtns) {
    btn.addEventListener('click', () => {
      const key = btn.getAttribute('data-fs-preset');
      if (key) {
        applyPreset(key);
        announcePolite(`Loaded preset: ${FS_PRESETS[key]?.label || key}`);
      }
    });
  }

  applyPreset('collapse_guard');
}

/* --------------------------------------------------------------------------
   Boot
   -------------------------------------------------------------------------- */

function initScrollableRegionsA11y() {
  const tableWraps = document.querySelectorAll('.table-wrap');
  tableWraps.forEach((wrap, idx) => {
    if (!wrap.hasAttribute('tabindex')) {
      wrap.setAttribute('tabindex', '0');
    }
    if (!wrap.hasAttribute('role')) {
      wrap.setAttribute('role', 'region');
    }
    if (!wrap.hasAttribute('aria-label') && !wrap.hasAttribute('aria-labelledby')) {
      const caption = wrap.querySelector('caption');
      const tableAria = wrap.querySelector('table')?.getAttribute('aria-label');
      const label = (caption?.textContent || tableAria || `Data table ${idx + 1}`).trim();
      wrap.setAttribute('aria-label', label);
    }
  });

  const codePres = document.querySelectorAll('.code-panel pre, pre.code-panel');
  codePres.forEach((pre, idx) => {
    if (pre.hasAttribute('hidden')) return;
    if (!pre.hasAttribute('tabindex')) {
      pre.setAttribute('tabindex', '0');
    }
    if (!pre.hasAttribute('role')) {
      pre.setAttribute('role', 'region');
    }
    if (!pre.hasAttribute('aria-label') && !pre.hasAttribute('aria-labelledby')) {
      const panel = pre.closest('.code-panel');
      const headerSpan = panel?.querySelector('.code-panel-header span, div > span');
      const label = (headerSpan?.textContent || `Code listing ${idx + 1}`).trim();
      pre.setAttribute('aria-label', label);
    }
  });

  const extraScrollables = document.querySelectorAll('.math-block, .diagram-frame, .lab-chart-box');
  extraScrollables.forEach((box, idx) => {
    if (!box.hasAttribute('tabindex')) {
      box.setAttribute('tabindex', '0');
    }
    if (!box.hasAttribute('role') && box.tagName !== 'FIGURE') {
      box.setAttribute('role', 'region');
    }
    if (!box.hasAttribute('aria-label') && !box.hasAttribute('aria-labelledby')) {
      const figCap = box.querySelector('figcaption, .math-caption');
      const svgAria = box.querySelector('svg')?.getAttribute('aria-label');
      const label = (figCap?.textContent || svgAria || `Scrollable figure ${idx + 1}`).trim().slice(0, 120);
      box.setAttribute('aria-label', label);
    }
  });
}

function boot() {
  initThemeSwitcher();
  initCopyAndDownloadHandlers();
  initTocSpy();
  initFellegiSunterLab();
  initScrollableRegionsA11y();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
