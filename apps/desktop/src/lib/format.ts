const INT_FORMATTER = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });

export function formatBytes(bytes?: number | null, decimals = 1, fallback = '0 MB'): string {
  if (bytes === undefined || bytes === null || Number.isNaN(bytes)) return fallback;
  const gb = bytes / (1024 * 1024 * 1024);
  return gb >= 1 ? `${gb.toFixed(decimals)} GB` : `${Math.round(bytes / (1024 * 1024))} MB`;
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
