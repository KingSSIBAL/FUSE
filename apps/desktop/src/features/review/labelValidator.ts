import { z } from 'zod';

export const ALLOWED_HOTKEYS = [
  'm',
  'M',
  'y',
  'Y',
  '1',
  'n',
  'N',
  '2',
  'u',
  'U',
  '3',
  'b',
  'B',
  'ArrowRight',
  'ArrowLeft',
  'Backspace',
  'Escape',
  'mod+z',
] as const;

export const SltPostMessageSchema = z.union([
  z.looseObject({
    type: z.literal('FUSE.columns'),
    nonce: z.string().min(22),
    all_columns: z.array(z.union([z.string(), z.number()])),
    visible_columns: z.array(z.union([z.string(), z.number()])).optional(),
  }),
  z.looseObject({ type: z.literal('FUSE.hotkey'), nonce: z.string().min(22), key: z.enum(ALLOWED_HOTKEYS) }),
  z.looseObject({
    type: z
      .string()
      .refine((t) => t !== 'FUSE.columns' && t !== 'FUSE.hotkey')
      .optional(),
    nonce: z.string().min(22),
    scores_visible: z.boolean(),
  }),
]);

export interface ValidatedLabelEntry {
  uid_l: string; src_l: string; uid_r: string; src_r: string; clerical_match_score: number | null;
  reviewer: string; queue_source: string; scores_visible: boolean; note?: string |
  null |
  undefined; confidence?: number |
  undefined;
}

const TRUE_SET = new Set(['match', '1', '1.0', 'yes', 'true']);
const FALSE_SET = new Set(['non_match', 'non-match', 'non match', 'no_match', '0', '0.0', 'no', 'false']);
const NULL_SET = new Set(['unsure', 'uncertain', '-1', '-1.0', 'skip']);
const QUEUE_SOURCES = new Set([
  'manual',
  'uncertain',
  'random',
  'suspicious',
  'simulation',
  'imported',
  'holdout',
  'bridge'
]);
const safeStr = (v: unknown): string => (typeof v === 'string' ||
  typeof v === 'number' ||
  typeof v === 'boolean'
  ? String(v).trim()
  : '');
const resolveStr = (a: unknown, b: unknown): string => safeStr(a) || safeStr(b);

function normalizeQueueSource(raw: unknown): string {
  if (typeof raw !== 'string') return 'uncertain';
  const s = raw.trim().toLowerCase();
  return QUEUE_SOURCES.has(s) ? s : 'uncertain';
}

function normalizeScore(rawScore: unknown, rawDecision: unknown): number | null {
  if (typeof rawScore === 'boolean') return rawScore ? 1.0 : 0.0;
  if (typeof rawDecision === 'boolean') return rawDecision ? 1.0 : 0.0;
  if (typeof rawScore === 'number' &&
    Number.isFinite(rawScore))
    return rawScore === -1
      ? null
      : rawScore >= 0.5
        ? 1.0
        : 0.0;
  const s = typeof rawScore === 'string' ? rawScore : typeof rawDecision === 'string' ? rawDecision : null;
  if (s === null) return null;
  const d = s.trim().toLowerCase();
  if (TRUE_SET.has(d)) return 1.0;
  if (FALSE_SET.has(d)) return 0.0;
  if (NULL_SET.has(d)) return null;
  const n = Number(d);
  return Number.isFinite(n) && d.length > 0 ? (n === -1 ? null : n >= 0.5 ? 1.0 : 0.0) : null;
}

const RowBatchSchema = z.array(
  z.record(z.string(), z.unknown())
    .refine((r) => resolveStr(r.uid_l, r.unique_id_l) !== '', 'Missing left identifier')
    .refine((r) => resolveStr(r.uid_r, r.unique_id_r) !== '', 'Missing right identifier')
    .transform((r): ValidatedLabelEntry => ({
      uid_l: resolveStr(r.uid_l, r.unique_id_l), src_l: resolveStr(r.src_l, r.source_dataset_l),
      uid_r: resolveStr(r.uid_r, r.unique_id_r), src_r: resolveStr(r.src_r, r.source_dataset_r),
      clerical_match_score: normalizeScore(r.clerical_match_score ?? r.label, r.decision),
      reviewer: typeof r.reviewer === 'string' && r.reviewer.trim() ? r.reviewer.trim() : 'reviewer',
      queue_source: normalizeQueueSource(r.queue_source),
      scores_visible: typeof r.scores_visible === 'boolean' ? r.scores_visible : false,
      note: typeof (r.note ?? r.notes) === 'string' ? String(r.note ?? r.notes).slice(0, 1000) : null,
      confidence: typeof r.confidence === 'number' &&
        Number.isFinite(r.confidence)
        ? Math.max(
          0,
          Math.min(
            1,
            r.confidence
          )
        )
        : undefined,
    })),
).min(1);

export function validateLabelPayload(data: unknown, expectedNonce?: string | null):
  | {
    valid: true;
    type: 'FUSE.labels';
    nonce?: string |
    undefined;
    scores_visible: boolean;
    rows: ValidatedLabelEntry[]
  }
  | { valid: false; error: string; details?: unknown } {
  if (!data || typeof data !== 'object') return { valid: false, error: 'Invalid label payload' };
  const raw = data as Record<string, unknown>;
  if (raw.type !== 'FUSE.labels' &&
    raw.type !== 'label_decision')
    return {
      valid: false,
      error: 'Invalid label payload'
    };
  if (!expectedNonce ||
    expectedNonce.length < 22 ||
    typeof raw.nonce !== 'string' ||
    raw.nonce !== expectedNonce)
    return {
      valid: false,
      error: 'Invalid postMessage nonce'
    };
  const rawRows = raw.type === 'FUSE.labels' ? raw.rows : [raw];
  if (!Array.isArray(rawRows) || rawRows.length === 0) return { valid: false, error: 'Invalid label payload' };
  const topSv = typeof raw.scores_visible === 'boolean' ? raw.scores_visible : undefined;
  const rowsHaveBooleanSv = rawRows.every((r) => Boolean(r) &&
    typeof r === 'object' &&
    typeof (r as Record<string, unknown>).scores_visible === 'boolean');
  if (topSv === undefined && !rowsHaveBooleanSv) return { valid: false, error: 'Missing scores_visible flag' };
  const rows = RowBatchSchema.safeParse(rawRows);
  if (!rows.success)
    return {
      valid: false,
      error: rows.error.issues[0]?.message ??
        'Invalid label payload',
      details: rows.error.issues
    };
  return {
    valid: true,
    type: 'FUSE.labels',
    nonce: raw.nonce,
    scores_visible: topSv ?? rows.data[0]?.scores_visible ?? false,
    rows: rows.data.map((r) => ({ ...r, scores_visible: topSv ?? r.scores_visible })),
  };
}
