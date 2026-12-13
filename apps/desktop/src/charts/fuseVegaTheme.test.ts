// @vitest-environment node
import { describe, it, expect } from 'vitest';
import {
  FUSE_DARK_CHART_THEME,
  FUSE_LIGHT_CHART_THEME,
  hasVegaSpecData,
} from './fuseVegaTheme';

describe('fuseVegaTheme theme tokens and hasVegaSpecData', () => {
  it('exposes light and dark theme configs with Okabe-Ito category palettes', () => {
    const lightRange = FUSE_LIGHT_CHART_THEME.range as { category: string[] };
    const darkRange = FUSE_DARK_CHART_THEME.range as { category: string[] };
    expect(lightRange.category).toContain('#000000');
    expect(darkRange.category).not.toContain('#000000');
    expect(darkRange.category).toContain('#F8FAFC');
  });

  it('handles primitives, arrays, JSON strings, malformed strings, and inherited datasets', () => {
    expect(hasVegaSpecData(null)).toBe(false);
    expect(hasVegaSpecData(undefined)).toBe(false);
    expect(hasVegaSpecData(42)).toBe(false);
    expect(hasVegaSpecData([])).toBe(false);
    expect(hasVegaSpecData([1])).toBe(true);
    expect(hasVegaSpecData('')).toBe(false);
    expect(hasVegaSpecData('   ')).toBe(false);
    expect(hasVegaSpecData('not-json-url')).toBe(true);
    expect(hasVegaSpecData(JSON.stringify({ data: { values: [{ x: 1 }] } }))).toBe(true);
    expect(hasVegaSpecData(JSON.stringify({ data: { values: [] } }))).toBe(false);
  });

  it('evaluates array data entries (values, url, named datasets, fallback objects, empty)', () => {
    expect(hasVegaSpecData({ data: [null, { values: [] }] })).toBe(false);
    expect(hasVegaSpecData({ data: [{ values: [{ a: 1 }] }] })).toBe(true);
    expect(hasVegaSpecData({ data: [{ values: { a: 1 } }] })).toBe(true);
    expect(hasVegaSpecData({ data: [{ url: '  ' }] })).toBe(false);
    expect(hasVegaSpecData({ data: [{ url: 'data.json' }] })).toBe(true);
    expect(hasVegaSpecData({ data: [{ name: '  ' }] })).toBe(false);
    expect(hasVegaSpecData({ data: [{ name: 'table' }] })).toBe(true);
    expect(hasVegaSpecData({ data: [{ name: 'table' }], datasets: { table: [] } })).toBe(false);
    expect(hasVegaSpecData({ data: [{ name: 'table' }], datasets: { table: [1] } })).toBe(true);
    expect(hasVegaSpecData({ data: [{ name: 'missing' }], datasets: { other: [1] } })).toBe(false);
    expect(hasVegaSpecData({ data: [{ sequence: { start: 0, stop: 5 } }] })).toBe(true);
  });

  it('evaluates object data, null data, nested layer/concat/spec, own datasets, and facet', () => {
    expect(hasVegaSpecData({ data: null })).toBe(false);
    expect(hasVegaSpecData({ data: { url: ' ' } })).toBe(false);
    expect(hasVegaSpecData({ data: { url: 'https://example.local/x.json' } })).toBe(true);
    expect(hasVegaSpecData({ data: { name: 'ds' } }, { ds: [{ a: 1 }] })).toBe(true);
    expect(hasVegaSpecData({ data: { name: 'ds' } }, { ds: [] })).toBe(false);
    expect(hasVegaSpecData({ data: { sequence: { start: 0, stop: 3 } } })).toBe(true);
    expect(hasVegaSpecData({ data: { sphere: true } })).toBe(true);
    expect(hasVegaSpecData({ data: { graticule: true } })).toBe(true);
    expect(hasVegaSpecData({ data: { custom: 1 } })).toBe(true);

    expect(hasVegaSpecData({ layer: [{ data: { values: [] } }, { data: { values: [{ x: 1 }] } }] })).toBe(true);
    expect(hasVegaSpecData({ vconcat: [{ data: { values: [] } }] })).toBe(false);
    expect(hasVegaSpecData({ spec: { data: { name: 'd' } }, datasets: { d: [{ y: 2 }] } })).toBe(true);
    expect(hasVegaSpecData({ datasets: { d: [{ y: 2 }] } })).toBe(true);
    expect(hasVegaSpecData({ datasets: { d: [] } })).toBe(false);
    expect(hasVegaSpecData({ facet: { row: { field: 'g' } } })).toBe(true);
    expect(hasVegaSpecData({})).toBe(false);
  });
});
