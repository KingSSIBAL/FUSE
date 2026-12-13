// @vitest-environment node
import { describe, it, expect } from 'vitest';
import fc from 'fast-check';
import { formatBytes, formatInt, formatProb, formatWeight } from './format';

describe('lib/format numeric and byte formatters (DESIGN_BRIEF.md §4)', () => {
  it('keeps formatBytes intact across nullish, non-finite, negative-zero, MB, and GB ranges', () => {
    expect(formatBytes(undefined)).toBe('0 MB');
    expect(formatBytes(null, 1, '—')).toBe('—');
    expect(formatBytes(Number.NaN)).toBe('0 MB');
    expect(formatBytes(Number.POSITIVE_INFINITY)).toBe('0 MB');
    expect(formatBytes(Number.NEGATIVE_INFINITY, 1, '—')).toBe('—');
    expect(formatBytes('512' as unknown as number)).toBe('0 MB');
    expect(formatBytes(-0)).toBe('0 MB');
    expect(formatBytes(-512)).toBe('0 MB');
    expect(formatBytes(512 * 1024 * 1024)).toBe('512 MB');
    expect(formatBytes(2.5 * 1024 * 1024 * 1024, 2)).toBe('2.50 GB');

    fc.assert(
      fc.property(fc.double({ min: -500_000, max: 1e13, noNaN: true, noDefaultInfinity: true }), (b) => {
        const out = formatBytes(b);
        expect(out).not.toBe('-0 MB');
        expect(out).not.toContain('Infinity');
      }),
    );
  });

  it('formats integers with en-US thousands separators via formatInt', () => {
    expect(formatInt(1_284_551)).toBe('1,284,551');
    expect(formatInt(0)).toBe('0');
    expect(formatInt(-0)).toBe('0');
    expect(formatInt(-12_500)).toBe('-12,500');
    expect(formatInt(999.6)).toBe('1,000');
    expect(formatInt(null)).toBe('—');
    expect(formatInt(undefined, '0')).toBe('0');
    expect(formatInt(Number.NaN)).toBe('—');
    expect(formatInt(Number.POSITIVE_INFINITY)).toBe('—');

    fc.assert(
      fc.property(fc.integer({ min: -100_000_000, max: 100_000_000 }), (n) => {
        const out = formatInt(n);
        expect(out).not.toBe('-0');
        expect(Number(out.replace(/,/g, ''))).toBe(n);
      }),
    );
  });

  it('formats match weights to 1 decimal place via formatWeight', () => {
    expect(formatWeight(2.4)).toBe('2.4');
    expect(formatWeight(2.46)).toBe('2.5');
    expect(formatWeight(2.46, true)).toBe('+2.5');
    expect(formatWeight(-1.44)).toBe('-1.4');
    expect(formatWeight(-1.44, true)).toBe('-1.4');
    expect(formatWeight(0, true)).toBe('0.0');
    expect(formatWeight(-0.01, true)).toBe('0.0');
    expect(formatWeight(0.04, true)).toBe('0.0');
    expect(formatWeight(null)).toBe('—');
    expect(formatWeight(undefined, false, 'N/A')).toBe('N/A');
    expect(formatWeight(Number.NaN)).toBe('—');
  });

  it('formats m/u and match probabilities to 3 decimal places via formatProb without false certainty on open (0, 1)', () => {
    expect(formatProb(0.8412)).toBe('0.841');
    expect(formatProb(0.8)).toBe('0.800');
    expect(formatProb(0)).toBe('0.000');
    expect(formatProb(1)).toBe('1.000');
    expect(formatProb(0.001)).toBe('0.001');
    expect(formatProb(0.999)).toBe('0.999');
    expect(formatProb(0.0004)).toBe('<0.001');
    expect(formatProb(1e-6)).toBe('<0.001');
    expect(formatProb(0.9996)).toBe('>0.999');
    expect(formatProb(0.999999)).toBe('>0.999');
    expect(formatProb(0.12, true)).toBe('+0.120');
    expect(formatProb(-0.03, true)).toBe('-0.030');
    expect(formatProb(0, true)).toBe('0.000');
    expect(formatProb(-0.0001, true)).toBe('0.000');
    expect(formatProb(null)).toBe('—');
    expect(formatProb(undefined, false, 'N/A')).toBe('N/A');
    expect(formatProb(Number.NEGATIVE_INFINITY)).toBe('—');

    fc.assert(
      fc.property(fc.double({ min: 1e-9, max: 0.999999999, noNaN: true }), (p) => {
        const out = formatProb(p);
        expect(out).not.toBe('0.000');
        expect(out).not.toBe('1.000');
      }),
    );
  });
});
