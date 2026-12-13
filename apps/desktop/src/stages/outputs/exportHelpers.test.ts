// @vitest-environment node
import { describe, it, expect } from 'vitest';
import { getPairsExportMeta, readResolvedPath } from './exportHelpers';

describe('exportHelpers pure metadata and resolved_path parsing', () => {
  it('resolves pairs export target versions across ready/unready and undefined inputs', () => {
    expect(getPairsExportMeta('pairs', 2, undefined, 0, undefined)).toEqual({
      activeVer: '2',
      targetVer: '2',
      needsFallbackPairs: false,
    });
    expect(getPairsExportMeta('pairs', 2, 'v1', undefined, undefined)).toEqual({
      activeVer: '2',
      targetVer: '1',
      needsFallbackPairs: true,
    });
    expect(getPairsExportMeta('clusters', 'v2', 1, 50, true)).toEqual({
      activeVer: '2',
      targetVer: '1',
      needsFallbackPairs: false,
    });
  });

  it('extracts trimmed resolved_path from params or params_json and ignores missing/blank values', () => {
    expect(readResolvedPath(undefined)).toBeUndefined();
    expect(readResolvedPath({ params: { resolved_path: '  C:/out/a.parquet  ' } })).toBe('C:/out/a.parquet');
    expect(readResolvedPath({ params_json: { resolved_path: 'C:/out/b.csv' } })).toBe('C:/out/b.csv');
    expect(readResolvedPath({ params_json: { resolved_path: '   ' } })).toBeUndefined();
    expect(readResolvedPath({ other: true })).toBeUndefined();
  });
});
