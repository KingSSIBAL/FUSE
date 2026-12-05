const INT_FORMATTER = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });

export function asStr(v: unknown, fallback = ''): string {
  if (typeof v === 'string' && v) return v;
  if (typeof v === 'number' && Number.isFinite(v)) return String(v);
  return fallback;
}

export function roundThreshold(v: number): number {
  return Math.max(-60, Math.min(60, Number(v.toFixed(1)))) || 0;
}

export function normalizeModelVer(raw: string | number): string {
  const s = String(raw).trim().replace(/^v+/i, '');
  const m = /^0*(\d+)$/.exec(s);
  return (m?.[1] ?? s.toLowerCase()) || '1';
}

export function formatBytes(bytes?: number | null, decimals = 1, fallback = '0 MB'): string {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes)) return fallback;
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(decimals)} GB`;
  const mb = Math.round(bytes / (1024 * 1024)) || 0;
  return `${mb} MB`;
}

export function formatInt(n?: number | null, fallback = '—'): string {
  if (typeof n !== 'number' || !Number.isFinite(n)) return fallback;
  const rounded = Math.round(n) || 0;
  return INT_FORMATTER.format(rounded);
}

export function formatWeight(w?: number | null, signed = false, fallback = '—'): string {
  if (typeof w !== 'number' || !Number.isFinite(w)) return fallback;
  const rounded = Math.round(w * 10) / 10 || 0;
  const formatted = rounded.toFixed(1);
  return signed && rounded > 0 ? `+${formatted}` : formatted;
}

export function formatProb(p?: number | null, signed = false, fallback = '—'): string {
  if (typeof p !== 'number' || !Number.isFinite(p)) return fallback;
  if (!signed) {
    if (p > 0 && p < 0.001) return '<0.001';
    if (p > 0.999 && p < 1) return '>0.999';
  }
  const rounded = Math.round(p * 1000) / 1000 || 0;
  const formatted = rounded.toFixed(3);
  return signed && rounded > 0 ? `+${formatted}` : formatted;
}
