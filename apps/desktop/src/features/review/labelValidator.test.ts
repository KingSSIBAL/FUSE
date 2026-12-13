// @vitest-environment node
import { describe, it, expect } from 'vitest';
import fc from 'fast-check';
import { validateLabelPayload } from './labelValidator';

const VALID_NONCE_22 = '1234567890123456789012';
const SHORT_NONCE_21 = '123456789012345678901';

describe('validateLabelPayload', () => {
  it('rejects non-objects, wrong types, invalid/short/missing nonces, and empty or non-array rows', () => {
    expect(validateLabelPayload(null, VALID_NONCE_22)).toEqual({ valid: false, error: 'Invalid label payload' });
    expect(validateLabelPayload('str', VALID_NONCE_22)).toEqual({ valid: false, error: 'Invalid label payload' });
    expect(validateLabelPayload({ type: 'unknown', nonce: VALID_NONCE_22 }, VALID_NONCE_22)).toEqual({
      valid: false,
      error: 'Invalid label payload',
    });

    expect(
      validateLabelPayload({ type: 'FUSE.labels', nonce: VALID_NONCE_22, rows: [] }, undefined),
    ).toEqual({ valid: false, error: 'Invalid postMessage nonce' });
    expect(
      validateLabelPayload({ type: 'FUSE.labels', nonce: SHORT_NONCE_21, rows: [{ uid_l: '1', uid_r: '2' }] }, SHORT_NONCE_21),
    ).toEqual({ valid: false, error: 'Invalid postMessage nonce' });
    expect(
      validateLabelPayload({ type: 'FUSE.labels', nonce: 123456, rows: [{ uid_l: '1', uid_r: '2' }] }, VALID_NONCE_22),
    ).toEqual({ valid: false, error: 'Invalid postMessage nonce' });
    expect(
      validateLabelPayload({ type: 'FUSE.labels', nonce: 'mismatch-nonce-22-char', rows: [{ uid_l: '1', uid_r: '2' }] }, VALID_NONCE_22),
    ).toEqual({ valid: false, error: 'Invalid postMessage nonce' });

    expect(
      validateLabelPayload({ type: 'FUSE.labels', nonce: VALID_NONCE_22, rows: [] }, VALID_NONCE_22),
    ).toEqual({ valid: false, error: 'Invalid label payload' });
    expect(
      validateLabelPayload({ type: 'FUSE.labels', nonce: VALID_NONCE_22, rows: 'not-array' }, VALID_NONCE_22),
    ).toEqual({ valid: false, error: 'Invalid label payload' });
  });

  it('accepts exact 22-char nonce, supports label_decision single-row payloads, and validates required left/right identifiers', () => {
    const single = validateLabelPayload(
      {
        type: 'label_decision',
        nonce: VALID_NONCE_22,
        scores_visible: false,
        uid_l: 0,
        unique_id_r: true,
        source_dataset_l: 'ds_a',
        src_r: false,
        decision: true,
        reviewer: '  alice  ',
        queue_source: '  HOLDOUT  ',
        notes: 'fallback note',
        confidence: 0.75,
      },
      VALID_NONCE_22,
    );

    expect(single).toEqual({
      valid: true,
      type: 'FUSE.labels',
      nonce: VALID_NONCE_22,
      scores_visible: false,
      rows: [
        {
          uid_l: '0',
          src_l: 'ds_a',
          uid_r: 'true',
          src_r: 'false',
          clerical_match_score: 1.0,
          reviewer: 'alice',
          queue_source: 'holdout',
          scores_visible: false,
          note: 'fallback note',
          confidence: 0.75,
        },
      ],
    });

    const missingSv = validateLabelPayload(
      { type: 'FUSE.labels', nonce: VALID_NONCE_22, rows: [{ uid_l: '1', uid_r: '2', label: 'match' }] },
      VALID_NONCE_22,
    );
    expect(missingSv).toEqual({ valid: false, error: 'Missing scores_visible flag' });

    const missingLeft = validateLabelPayload(
      { type: 'FUSE.labels', nonce: VALID_NONCE_22, scores_visible: true, rows: [{ uid_l: '   ', uid_r: '2' }] },
      VALID_NONCE_22,
    );
    expect(missingLeft.valid).toBe(false);
    if (!missingLeft.valid) {
      expect(missingLeft.error).toBe('Missing left identifier');
      expect(Array.isArray(missingLeft.details)).toBe(true);
    }

    const missingRight = validateLabelPayload(
      { type: 'FUSE.labels', nonce: VALID_NONCE_22, scores_visible: true, rows: [{ uid_l: '1', uid_r: {}, unique_id_r: null }] },
      VALID_NONCE_22,
    );
    expect(missingRight.valid).toBe(false);
    if (!missingRight.valid) {
      expect(missingRight.error).toBe('Missing right identifier');
    }
  });
});

describe('validateLabelPayload score, reviewer, queue_source, note, and confidence normalization', () => {
  it('normalizes boolean, numeric, string-set, numeric-string, empty/whitespace, and NaN scores accurately', () => {
    const res = validateLabelPayload(
      {
        type: 'FUSE.labels',
        nonce: VALID_NONCE_22,
        scores_visible: true,
        rows: [
          { uid_l: '1', uid_r: '2', clerical_match_score: true },
          { uid_l: '1', uid_r: '2', clerical_match_score: false },
          { uid_l: '1', uid_r: '2', decision: false },
          { uid_l: '1', uid_r: '2', clerical_match_score: 0, label: 1 },
          { uid_l: '1', uid_r: '2', clerical_match_score: -1 },
          { uid_l: '1', uid_r: '2', clerical_match_score: 0.5 },
          { uid_l: '1', uid_r: '2', clerical_match_score: 0.49 },
          { uid_l: '1', uid_r: '2', clerical_match_score: Number.NaN, decision: 'non-match' },
          { uid_l: '1', uid_r: '2', label: '0.5' },
          { uid_l: '1', uid_r: '2', label: '0.49' },
          { uid_l: '1', uid_r: '2', label: '-1.00' },
          { uid_l: '1', uid_r: '2', label: '   ' },
          { uid_l: '1', uid_r: '2', decision: 'not-a-number' },
          { uid_l: '1', uid_r: '2', decision: 'SKIP' },
          { uid_l: '1', uid_r: '2' },
        ],
      },
      VALID_NONCE_22,
    );

    expect(res.valid).toBe(true);
    if (res.valid) {
      expect(res.rows.map((r) => r.clerical_match_score)).toEqual([
        1.0, 0.0, 0.0, 0.0, null, 1.0, 0.0, 0.0, 1.0, 0.0, null, null, null, null, null,
      ]);
    }
  });
});

describe('validateLabelPayload metadata, visibility, note, and confidence normalization', () => {
  it('normalizes reviewer, queue_source, scores_visible precedence, note truncation, and confidence bounds', () => {
    const exact1000 = 'a'.repeat(1000);
    const over1000 = `${exact1000}z`;
    const res = validateLabelPayload(
      {
        type: 'FUSE.labels',
        nonce: VALID_NONCE_22,
        scores_visible: false,
        rows: [
          {
            uid_l: '1',
            uid_r: '2',
            reviewer: '   ',
            queue_source: 123,
            scores_visible: true,
            note: '',
            notes: 'ignored-because-note-is-defined',
            confidence: 0,
          },
          {
            uid_l: '3',
            uid_r: '4',
            reviewer: 99,
            queue_source: 'BRIDGE',
            note: over1000,
            confidence: Number.NaN,
          },
          {
            uid_l: '5',
            uid_r: '6',
            queue_source: 'unknown_source',
            note: 42,
            confidence: 2.5,
          },
          {
            uid_l: '7',
            uid_r: '8',
            queue_source: 'suspicious',
            note: exact1000,
            confidence: -0.5,
          },
        ],
      },
      VALID_NONCE_22,
    );

    expect(res.valid).toBe(true);
    if (res.valid) {
      expect(res.scores_visible).toBe(false);
      expect(res.rows[0]).toMatchObject({
        reviewer: 'reviewer',
        queue_source: 'uncertain',
        scores_visible: false,
        note: '',
        confidence: 0,
      });
      expect(res.rows[1]).toMatchObject({
        reviewer: 'reviewer',
        queue_source: 'bridge',
        scores_visible: false,
        note: exact1000,
        confidence: undefined,
      });
      expect(res.rows[2]).toMatchObject({
        queue_source: 'uncertain',
        note: null,
        confidence: 1,
      });
      expect(res.rows[3]).toMatchObject({
        queue_source: 'suspicious',
        note: exact1000,
        confidence: 0,
      });
    }

    const invalidRowOnlyVis = validateLabelPayload(
      {
        type: 'FUSE.labels',
        nonce: VALID_NONCE_22,
        rows: [
          { uid_l: '1', uid_r: '2', scores_visible: true },
          { uid_l: '3', uid_r: '4', scores_visible: 'invalid' },
        ],
      },
      VALID_NONCE_22,
    );
    expect(invalidRowOnlyVis).toEqual({ valid: false, error: 'Missing scores_visible flag' });

    const rowOnlyVis = validateLabelPayload(
      {
        type: 'FUSE.labels',
        nonce: VALID_NONCE_22,
        rows: [
          { uid_l: '1', uid_r: '2', scores_visible: true },
          { uid_l: '3', uid_r: '4', scores_visible: false },
        ],
      },
      VALID_NONCE_22,
    );
    expect(rowOnlyVis.valid).toBe(true);
    if (rowOnlyVis.valid) {
      expect(rowOnlyVis.scores_visible).toBe(true);
      expect(rowOnlyVis.rows[0]?.scores_visible).toBe(true);
      expect(rowOnlyVis.rows[1]?.scores_visible).toBe(false);
    }
  });
});

const NONCE_ARB = fc.string({ minLength: 22, maxLength: 32 }).filter((s) => s.trim().length > 0);
const NON_EMPTY_ID_ARB = fc.string({ minLength: 1, maxLength: 24 }).filter((s) => s.trim().length > 0);
const VALID_SCORE_INPUT_ARB = fc.oneof(
  fc.boolean(),
  fc.constant(-1),
  fc.double({ min: 0, max: 1, noNaN: true }),
  fc.constantFrom('match', '1', 'yes', 'true', 'non_match', 'non-match', '0', 'no', 'false', 'unsure', '-1', 'skip'),
);

describe('validateLabelPayload fast-check hostile postMessage properties: nonces & frames', () => {
  it('strictly rejects missing, short, non-string, or mismatched 128-bit nonces', () => {
    fc.assert(
      fc.property(
        NONCE_ARB,
        fc.oneof(
          fc.constant(undefined),
          fc.constant(null),
          fc.integer(),
          fc.boolean(),
          fc.string({ maxLength: 21 }),
          NONCE_ARB,
        ),
        (expectedNonce, candidateNonce) => {
          fc.pre(candidateNonce !== expectedNonce);
          const payload = {
            type: 'FUSE.labels',
            nonce: candidateNonce,
            rows: [{ uid_l: '1', uid_r: '2', label: 1 }],
          };
          const res = validateLabelPayload(payload, expectedNonce);
          expect(res.valid).toBe(false);
          if (!res.valid) {
            expect(res.error).toBe('Invalid postMessage nonce');
          }
        },
      ),
    );
  });

  it('rejects wrong-origin wrappers, malformed output_data, non-array rows, and missing identifiers', () => {
    fc.assert(
      fc.property(
        NONCE_ARB,
        fc.oneof(
          fc.constant(null),
          fc.constant(undefined),
          fc.string(),
          fc.integer(),
          fc.record({
            origin: fc.webUrl(),
            data: fc.record({ type: fc.constant('FUSE.labels'), nonce: NONCE_ARB }),
          }),
          fc.record({
            type: fc.constant('FUSE.labels'),
            nonce: NONCE_ARB,
            output_data: fc.anything(),
          }),
          fc.record({
            type: fc.constant('FUSE.labels'),
            nonce: NONCE_ARB,
            rows: fc.oneof(fc.constant([]), fc.string(), fc.integer(), fc.constant(null), fc.array(fc.constant({ uid_l: '  ', uid_r: '2' }), { minLength: 1, maxLength: 3 })),
          }),
          fc.record({
            type: fc.string().filter((t) => t !== 'FUSE.labels' && t !== 'label_decision'),
            nonce: NONCE_ARB,
            rows: fc.constant([{ uid_l: '1', uid_r: '2' }]),
          }),
        ),
        (expectedNonce, frame) => {
          const normalized =
            frame && typeof frame === 'object' && !Array.isArray(frame) && 'nonce' in frame
              ? { ...frame, nonce: expectedNonce }
              : frame;
          const res = validateLabelPayload(normalized, expectedNonce);
          expect(res.valid).toBe(false);
        },
      ),
    );
  });
});

describe('validateLabelPayload fast-check hostile postMessage properties: pollution, scores & valid payloads', () => {
  it('neutralizes prototype-pollution keys (__proto__/constructor/prototype) and rejects non-boolean scores_visible types (F-023)', () => {
    const invalidSvArb = fc.oneof(
      fc.string(),
      fc.integer(),
      fc.constant(null),
      fc.constant(undefined),
      fc.array(fc.boolean()),
      fc.record({ ok: fc.boolean() }),
    );
    fc.assert(
      fc.property(
        NONCE_ARB,
        NON_EMPTY_ID_ARB,
        NON_EMPTY_ID_ARB,
        invalidSvArb,
        invalidSvArb,
        (nonce, uidL, uidR, topSv, rowSv) => {
          const rejected = validateLabelPayload(
            {
              type: 'FUSE.labels',
              nonce,
              ...(topSv !== undefined ? { scores_visible: topSv } : {}),
              rows: [
                {
                  uid_l: uidL,
                  uid_r: uidR,
                  clerical_match_score: 1,
                  ...(rowSv !== undefined ? { scores_visible: rowSv } : {}),
                },
              ],
            },
            nonce,
          );
        expect(rejected.valid).toBe(false);

        const parsedPayload = JSON.parse(
          JSON.stringify({
            type: 'FUSE.labels',
            nonce,
            scores_visible: false,
            rows: [{ uid_l: uidL, uid_r: uidR, clerical_match_score: 1 }],
          }),
        ) as Record<string, unknown>;
        Object.defineProperty(parsedPayload, '__proto__', { value: { polluted: true }, enumerable: true, configurable: true });
        const row0 = (parsedPayload['rows'] as Array<Record<string, unknown>>)[0]!;
        Object.defineProperty(row0, '__proto__', { value: { polluted: true }, enumerable: true, configurable: true });
        row0['constructor'] = { prototype: { polluted: true } };

        const res = validateLabelPayload(parsedPayload, nonce);
        expect('polluted' in ({} as Record<string, unknown>)).toBe(false);
        expect(res.valid).toBe(true);
        if (res.valid) {
          expect(res.scores_visible).toBe(false);
          expect(res.rows[0]?.scores_visible).toBe(false);
          expect(Object.prototype.hasOwnProperty.call(res.rows[0], '__proto__')).toBe(false);
          expect(Object.prototype.hasOwnProperty.call(res.rows[0], 'constructor')).toBe(false);
        }

        const onlyProto = JSON.parse(`{"type":"FUSE.labels","nonce":${JSON.stringify(nonce)},"scores_visible":true,"rows":[{"__proto__":{"uid_l":"1"},"constructor":{"uid_r":"2"}}]}`) as unknown;
        expect(validateLabelPayload(onlyProto, nonce).valid).toBe(false);
      }),
    );
  });
});

describe('validateLabelPayload fast-check non-finite & valid numeric properties', () => {
  it('never promotes non-finite scores (NaN, Infinity, -Infinity) or non-finite confidence into valid numeric labels', () => {
    const nonFiniteArb = fc.constantFrom(
      Number.NaN,
      Number.POSITIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
      '1e999',
      '-1e999',
    );
    const badConfArb = fc.constantFrom(Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY);
    fc.assert(
      fc.property(
        NONCE_ARB,
        NON_EMPTY_ID_ARB,
        NON_EMPTY_ID_ARB,
        nonFiniteArb,
        badConfArb,
        (nonce, uidL, uidR, badScore, badConf) => {
        const res = validateLabelPayload(
          {
            type: 'FUSE.labels',
            nonce,
            scores_visible: false,
            rows: [{ uid_l: uidL, uid_r: uidR, clerical_match_score: badScore, confidence: badConf }],
          },
          nonce,
        );
        expect(res.valid).toBe(true);
        if (res.valid) {
          expect(res.rows[0]?.clerical_match_score).toBeNull();
          expect(res.rows[0]?.confidence).toBeUndefined();
        }
      }),
    );
  });

  it('accepts arbitrary valid FUSE.labels frames and enforces normalized invariants', () => {
    const queueSourceArb = fc.constantFrom('manual', 'uncertain', 'random', 'suspicious', 'simulation', 'imported', 'holdout', 'bridge', '  BRIDGE  ', 'unknown');
    fc.assert(
      fc.property(
        NONCE_ARB,
        fc.option(fc.boolean(), { nil: undefined }),
        fc.array(
          fc.record({
            uid_l: NON_EMPTY_ID_ARB,
            uid_r: NON_EMPTY_ID_ARB,
            src_l: fc.string({ maxLength: 12 }),
            src_r: fc.string({ maxLength: 12 }),
            clerical_match_score: VALID_SCORE_INPUT_ARB,
            queue_source: queueSourceArb,
            note: fc.string({ maxLength: 1200 }),
            confidence: fc.double({ min: -5, max: 5, noNaN: true }),
          }),
          { minLength: 1, maxLength: 5 },
        ),
        (nonce, topVis, rows) => {
          const res = validateLabelPayload(
            { type: 'FUSE.labels', nonce, ...(topVis !== undefined ? { scores_visible: topVis } : {}), rows },
            nonce,
          );
          if (topVis === undefined) {
            expect(res.valid).toBe(false);
            return;
          }
          expect(res.valid).toBe(true);
          if (res.valid) {
            expect(res.rows).toHaveLength(rows.length);
            for (const entry of res.rows) {
              expect(entry.uid_l.length).toBeGreaterThan(0);
              expect(entry.uid_r.length).toBeGreaterThan(0);
              expect([null, 0.0, 1.0]).toContain(entry.clerical_match_score);
              expect((entry.note ?? '').length).toBeLessThanOrEqual(1000);
              if (entry.confidence !== undefined) {
                expect(entry.confidence).toBeGreaterThanOrEqual(0);
                expect(entry.confidence).toBeLessThanOrEqual(1);
              }
              expect(entry.scores_visible).toBe(topVis);
            }
          }
        },
      ),
    );
  });
});
