import { describe, it, expect } from 'vitest';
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
      scores_visible: undefined,
      rows: [
        {
          uid_l: '0',
          src_l: 'ds_a',
          uid_r: 'true',
          src_r: 'false',
          clerical_match_score: 1.0,
          reviewer: 'alice',
          queue_source: 'holdout',
          scores_visible: undefined,
          note: 'fallback note',
          confidence: 0.75,
        },
      ],
    });

    const missingLeft = validateLabelPayload(
      { type: 'FUSE.labels', nonce: VALID_NONCE_22, rows: [{ uid_l: '   ', uid_r: '2' }] },
      VALID_NONCE_22,
    );
    expect(missingLeft.valid).toBe(false);
    if (!missingLeft.valid) {
      expect(missingLeft.error).toBe('Missing left identifier');
      expect(Array.isArray(missingLeft.details)).toBe(true);
    }

    const missingRight = validateLabelPayload(
      { type: 'FUSE.labels', nonce: VALID_NONCE_22, rows: [{ uid_l: '1', uid_r: {}, unique_id_r: null }] },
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

    const rowOnlyVis = validateLabelPayload(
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
    expect(rowOnlyVis.valid).toBe(true);
    if (rowOnlyVis.valid) {
      expect(rowOnlyVis.scores_visible).toBeUndefined();
      expect(rowOnlyVis.rows[0]?.scores_visible).toBe(true);
      expect(rowOnlyVis.rows[1]?.scores_visible).toBeUndefined();
    }
  });
});
