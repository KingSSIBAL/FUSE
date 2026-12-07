export const OKABE_ITO_PALETTE = [
  '#0072B2',
  '#E69F00',
  '#009E73',
  '#CC79A7',
  '#56B4E9',
  '#D55E00',
  '#F0E442',
  '#000000'
] as const;
export const DIVERGING_MATCH_WEIGHT_PALETTE = ['#C2410C', '#94A3B8', '#0072B2'] as const;
export const DARK_DIVERGING_MATCH_WEIGHT_PALETTE = ['#FB923C', '#64748B', '#60A5FA'] as const;

function getFuseVegaTheme(isDark: boolean): Record<string, unknown> {
  const textColor = isDark ? '#f8fafc' : '#0F172A', subtitleColor = isDark ? '#94a3b8' : '#475569';
  const axisTitleColor = isDark
    ? '#cbd5e1'
    : '#334155',
    axisColor = isDark
      ? '#475569'
      : '#CBD5E1',
    gridColor = isDark
      ? '#1F2937'
      : '#E2E8F0';
  const font = "'Inter Variable', system-ui, -apple-system, sans-serif";
  return {
    background: 'transparent', view: { stroke: 'transparent' }, font,
    title: { color: textColor, subtitleColor, font, fontSize: 13, fontWeight: 'bold', anchor: 'start', offset: 10 },
    header: {
      labelColor: textColor,
      titleColor: axisTitleColor,
      labelFontSize: 12,
      titleFontSize: 12,
      labelFont: font,
      titleFont: font
    },
    axis: {
      domainColor: axisColor,
      gridColor,
      gridOpacity: 0.6,
      tickColor: axisColor,
      labelColor: subtitleColor,
      titleColor: axisTitleColor,
      labelFontSize: 12,
      titleFontSize: 12,
      labelFont: font,
      titleFont: font,
      titleFontWeight: 500
    },
    legend: {
      labelColor: textColor,
      titleColor: textColor,
      labelFontSize: 12,
      titleFontSize: 12,
      labelFont: font,
      titleFont: font,
      symbolType: 'circle'
    },
    line: { strokeWidth: 2 }, rule: { color: '#94A3B8', strokeDash: [4, 4] }, text: { fill: textColor, font },
    range: {
      category: isDark ? OKABE_ITO_PALETTE.map((c) => (c === '#000000' ? '#F8FAFC' : c)) : [...OKABE_ITO_PALETTE],
      diverging: isDark ? [...DARK_DIVERGING_MATCH_WEIGHT_PALETTE] : [...DIVERGING_MATCH_WEIGHT_PALETTE],
      ramp: isDark ? ['#134E4A', '#0F766E', '#2DD4BF', '#CCFBF1'] : ['#CCFBF1', '#0F766E', '#134E4A'],
    },
  };
}

export const FUSE_DARK_CHART_THEME = getFuseVegaTheme(true);
export const FUSE_LIGHT_CHART_THEME = getFuseVegaTheme(false);

function hasNonEmptyEntries(val: unknown): boolean {
  if (Array.isArray(val)) return val.length > 0;
  return Boolean(val && typeof val === 'object' && Object.keys(val).length > 0);
}

function isNamedDatasetNonEmpty(name: string, datasets?: Record<string, unknown>): boolean {
  const trimmed = name.trim();
  if (!trimmed) return false;
  if (!datasets) return true;
  if (Object.prototype.hasOwnProperty.call(datasets, trimmed)) return hasNonEmptyEntries(datasets[trimmed]);
  return false;
}

export function hasVegaSpecData(spec: unknown, datasets?: Record<string, unknown>): boolean {
  if (!spec) return false;
  if (Array.isArray(spec)) return spec.length > 0;
  const inherited = datasets && typeof datasets === 'object' && !Array.isArray(datasets) ? datasets : undefined;
  if (typeof spec === 'string') {
    try {
      return hasVegaSpecData(
        JSON.parse(spec),
        inherited
      );
    } catch {
      return spec.trim().length > 0;
    }
  }
  if (typeof spec !== 'object') return false;
  const obj = spec as Record<string, unknown>;
  const ownDatasets = obj['datasets'] && typeof obj['datasets'] === 'object' && !Array.isArray(obj['datasets'])
    ? (obj['datasets'] as Record<string, unknown>)
    : undefined;
  const activeDatasets = inherited ? (ownDatasets ? { ...inherited, ...ownDatasets } : inherited) : ownDatasets;

  let explicitEmptyData = false;
  if (Array.isArray(obj['data'])) {
    const hasEntry = obj['data'].some((d) => {
      if (!d || typeof d !== 'object') return false;
      const rec = d as Record<string, unknown>;
      if ('values' in rec) return hasNonEmptyEntries(rec['values']);
      if (typeof rec['url'] === 'string') return rec['url'].trim().length > 0;
      if (typeof rec['name'] === 'string') return isNamedDatasetNonEmpty(rec['name'], activeDatasets);
      return Object.keys(rec).length > 0;
    });
    if (hasEntry) return true;
    explicitEmptyData = true;
  } else if (obj['data'] && typeof obj['data'] === 'object') {
    const dataObj = obj['data'] as Record<string, unknown>;
    if ('values' in dataObj) {
      if (hasNonEmptyEntries(dataObj['values'])) return true;
      explicitEmptyData = true;
    } else if (typeof dataObj['url'] === 'string') {
      if (dataObj['url'].trim().length > 0) return true;
      explicitEmptyData = true;
    } else if (typeof dataObj['name'] === 'string') {
      if (isNamedDatasetNonEmpty(dataObj['name'], activeDatasets)) return true;
      explicitEmptyData = true;
    } else if (dataObj['sequence'] || dataObj['sphere'] || dataObj['graticule'] || Object.keys(dataObj).length > 0) {
      return true;
    }
  } else if ('data' in obj && !obj['data']) {
    explicitEmptyData = true;
  }

  let hasChildSpec = false;
  for (const key of ['layer', 'concat', 'vconcat', 'hconcat'] as const) {
    const arr = obj[key];
    if (Array.isArray(arr) && arr.length > 0) {
      hasChildSpec = true;
      if (arr.some((child) => hasVegaSpecData(child, activeDatasets))) return true;
    }
  }
  if (obj['spec'] && typeof obj['spec'] === 'object') return hasVegaSpecData(obj['spec'], activeDatasets);
  if (hasChildSpec || explicitEmptyData) return false;
  if (ownDatasets) return Object.values(ownDatasets).some(hasNonEmptyEntries);
  if (obj['facet'] && typeof obj['facet'] === 'object') return true;
  return false;
}
