import { unwrap, type ApiClient } from '@/api/client';
import { getTableSchemaApiV1TablesTableNameSchemaGet } from '@/api/generated/endpoints';
import { isGroundTruthOrInternalColumn } from '@/lib/columnUtils';

export interface ColumnMappingPair {
  id: string;
  sourceLCol: string;
  sourceRCol: string;
  canonicalName: string;
  semanticType: string;
  isMapped: boolean;
}

export const sanitizeCanon = (raw: string, fb: string): string =>
  (raw.trim() || fb).replace(/[^A-Za-z0-9_]/g, '_').replace(/^([0-9])/, 'col_$1');

export async function resolveSchemaCols(
  client: ApiClient,
  src: string,
  rawCols?: string[],
  fb: string[] = [],
): Promise<string[]> {
  const clean = (cols: string[]) => cols.filter((c) => c !== '__row' && !isGroundTruthOrInternalColumn(c));
  const cfgCols = clean(rawCols ?? []);
  if (cfgCols.length > 0) return cfgCols;
  const s = await getTableSchemaApiV1TablesTableNameSchemaGet(src, { client })
    .then(unwrap)
    .catch(() =>
      getTableSchemaApiV1TablesTableNameSchemaGet(`src_${src}`, { client }).then(unwrap).catch(() => null),
    );
  const raw = s?.columns?.map((c) => c.name);
  return clean(raw && raw.length > 0 ? raw : fb);
}

export function buildLoadedPairs(
  colsL: string[],
  existingL: Record<string, string>,
  existingR: Record<string, string>,
  colsR: string[] = [],
): ColumnMappingPair[] {
  const validColsL = colsL.filter((c) => Boolean(c) && !isGroundTruthOrInternalColumn(c));
  const validSetL = new Set(validColsL);
  const validColsR = colsR.filter((c) => Boolean(c) && !isGroundTruthOrInternalColumn(c));
  const rByLow = new Map(validColsR.map((c) => [c.toLowerCase(), c]));
  const canonL: Record<string, string> = {};
  const canonR: Record<string, string> = {};
  for (const [c, k] of Object.entries(existingL)) {
    if (c && k && !isGroundTruthOrInternalColumn(c) && !isGroundTruthOrInternalColumn(k)) canonL[k] = c;
  }
  for (const [c, k] of Object.entries(existingR)) {
    if (c && k && !isGroundTruthOrInternalColumn(c) && !isGroundTruthOrInternalColumn(k)) canonR[k] = c;
  }
  const claimedL = new Set(Object.values(canonL));
  const claimedR = new Set(Object.values(canonR));
  const pairs: ColumnMappingPair[] = [];
  const hasSavedR = Object.keys(canonR).length > 0;
  for (const canon of new Set([...Object.keys(canonL), ...Object.keys(canonR)])) {
    if (isGroundTruthOrInternalColumn(canon)) continue;
    const leftCol = canonL[canon] ?? (validSetL.has(canon) && !claimedL.has(canon) ? canon : '');
    if (!leftCol) continue;
    claimedL.add(leftCol);
    const autoR = !hasSavedR ? (rByLow.get(canon.toLowerCase()) ?? rByLow.get(leftCol.toLowerCase())) : undefined;
    const matchedR = canonR[canon] ?? (autoR && !claimedR.has(autoR) ? autoR : '');
    if (matchedR) claimedR.add(matchedR);
    pairs.push({
      id: `m_${String(pairs.length)}`,
      sourceLCol: leftCol,
      sourceRCol: matchedR,
      canonicalName: canon,
      semanticType: 'text',
      isMapped: Boolean(matchedR),
    });
  }
  for (const col of validColsL) {
    if (claimedL.has(col)) continue;
    const autoR = !hasSavedR ? rByLow.get(col.toLowerCase()) : undefined;
    const matchedR = autoR && !claimedR.has(autoR) ? autoR : '';
    if (matchedR) claimedR.add(matchedR);
    pairs.push({
      id: `m_${String(pairs.length)}`,
      sourceLCol: col,
      sourceRCol: matchedR,
      canonicalName: col,
      semanticType: 'text',
      isMapped: Boolean(matchedR),
    });
  }
  return pairs;
}

export function findDuplicateRightColumns(pairs: ColumnMappingPair[]): string[] {
  const seen = new Set<string>();
  const dupes = new Set<string>();
  for (const m of pairs) {
    if (m.isMapped && m.sourceLCol && m.sourceRCol) {
      if (seen.has(m.sourceRCol)) dupes.add(m.sourceRCol);
      else seen.add(m.sourceRCol);
    }
  }
  return Array.from(dupes);
}

export function pairsToMappingRecords(pairs: ColumnMappingPair[]): {
  mappingL: Record<string, string>;
  mappingR: Record<string, string>;
} {
  const mappingL: Record<string, string> = {};
  const mappingR: Record<string, string> = {};
  for (const m of pairs) {
    if (m.isMapped && m.sourceLCol && m.sourceRCol) {
      const canon = sanitizeCanon(m.canonicalName, m.sourceLCol);
      mappingL[m.sourceLCol] = canon;
      mappingR[m.sourceRCol] = canon;
    }
  }
  return { mappingL, mappingR };
}

export function buildMergedMappings(
  mappings: ColumnMappingPair[],
  rightName: string,
  leftMap: Record<string, string>,
  spokesMap: Record<string, Record<string, string>>,
): {
  mergedL: Record<string, string>;
  mappingR: Record<string, string>;
  nextSpokes: Record<string, Record<string, string>>;
  errorMsg: string | null;
} {
  const { mappingL, mappingR } = pairsToMappingRecords(mappings);
  const nextSpokes = { ...spokesMap, [rightName]: mappingR };
  const mergedL = { ...leftMap, ...mappingL };
  for (const m of mappings) {
    const canon = sanitizeCanon(m.canonicalName, m.sourceLCol);
    if (
      !m.isMapped &&
      !Object.entries(nextSpokes).some(
        ([sp, map]) =>
          sp !== rightName && (Object.values(map).includes(canon) || Object.values(map).includes(m.canonicalName)),
      )
    ) {
      delete mergedL[m.sourceLCol];
    }
  }
  const activeCanons = mappings
    .filter((m) => m.isMapped && m.sourceLCol && m.sourceRCol)
    .map((m) => sanitizeCanon(m.canonicalName, m.sourceLCol));
  if (
    activeCanons.some((c) => c.toLowerCase() === '__row') ||
    Object.values(mergedL).some((c) => c.toLowerCase() === '__row')
  ) {
    return { mergedL, mappingR, nextSpokes, errorMsg: 'Canonical column name "__row" is reserved.' };
  }
  const seenCanon = new Set<string>();
  const dupCanons = new Set<string>();
  for (const c of activeCanons) {
    const k = c.toLowerCase();
    if (seenCanon.has(k)) dupCanons.add(c);
    else seenCanon.add(k);
  }
  const seenMerged = new Set<string>();
  for (const c of Object.values(mergedL)) {
    const k = c.toLowerCase();
    if (seenMerged.has(k)) dupCanons.add(c);
    else seenMerged.add(k);
  }
  if (dupCanons.size > 0) {
    return {
      mergedL,
      mappingR,
      nextSpokes,
      errorMsg: `Duplicate canonical column name (${Array.from(dupCanons).join(', ')}).`,
    };
  }
  return { mergedL, mappingR, nextSpokes, errorMsg: null };
}
